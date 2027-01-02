"""Reconcile one pushing maneuver and prediction horizon using saved decisions and traces."""

import csv
from collections import defaultdict
from copy import deepcopy
from itertools import product

import numpy as np

from experiments.pushing_horizons.design import check_groups
from rechunk.io import atomic, read_json, write_csv, write_text
from rechunk.recovery import telemetry
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.pushing import ACTION_LIMIT, DT

from . import pushing, pushing_jobs, pushing_paths, pushing_windows
from . import pushing_bounds as bounds
from . import pushing_bounds_report as bounded
from . import pushing_report as report
from .pushing_paths import METHODS as PRIMARY

MATCHED = bounds.MATCHED["constrained"]
GATE_EVENTS = ("safe_final_success", "collision", "crossed")
GATE_METRICS = (*GATE_EVENTS, "clearance_m")
PREFIX = ("prefix_collision", "prefix_clearance_m")


def _check_prefixes(groups, data, cfg):
    """Rebuild the inherited clearance before attributing any outcome to a student."""
    replay = deepcopy(groups)
    pushing_paths.annotate_handoffs(replay, data, cfg)
    for (_, _, rows), (_, _, computed) in zip(groups, replay, strict=True):
        for saved, expected in zip(rows, computed, strict=True):
            if saved["prefix_collision"] is not expected["prefix_collision"] or not np.isclose(
                saved["prefix_clearance_m"], expected["prefix_clearance_m"], atol=1e-12, rtol=0
            ):
                raise ValueError("Incorrect inherited passage clearance")


def _merge_passage(scores, extra):
    """Align the gate diagnostics with the pose scores without changing either definition."""
    if scores.keys() != extra.keys():
        raise ValueError("Unpaired passage splits")
    for split, values in scores.items():
        events = extra[split]
        final = values["final_success"]
        if set(events) != set(GATE_METRICS) or any(
            x.shape != final.shape or not np.isfinite(x).all() for x in events.values()
        ):
            raise ValueError(f"Invalid passage scores for {split}")
        if any(not np.isin(events[k], (0, 1)).all() for k in GATE_EVENTS):
            raise ValueError(f"Invalid passage event for {split}")
        safe = final & np.logical_not(events["collision"]) & events["crossed"].astype(bool)
        if not np.array_equal(events["safe_final_success"], safe) or not np.array_equal(
            events["collision"], events["clearance_m"] <= 0
        ):
            raise ValueError(f"Wrong collision-free success for {split}")
        values.update(events)


def _trials(writer, groups, scores, key):
    """Export trial events once. Group and row identify the same handoff across policies."""
    index = defaultdict(int)
    for group, (_, step, rows) in enumerate(groups):
        for i, row in enumerate(rows):
            split = row["type"]
            values = scores[split]
            fields = ("success", "final_success")
            if "collision" in values:
                fields += GATE_METRICS
            writer.writerow(
                dict(
                    **key,
                    group=group,
                    row=i,
                    handoff_step=step,
                    split=split,
                    **{k: row.get(k) for k in ("phase", "draw", "dx", "dy")},
                    **{k: row[k] for k in PREFIX if "collision" in values},
                    **{k: values[k][index[split]] for k in fields},
                )
            )
            index[split] += 1


def _compare(rows, key, policy, scores, fallback, reference):
    start = len(rows)
    report._compare(rows, key, policy, scores, fallback, reference)
    for row in rows[start:]:
        left = scores[row["split"]]
        if "collision" not in left:
            continue
        right = reference[1][row["split"]]
        for k in GATE_METRICS:
            a, b = left[k], right[k]
            row[f"delta_{k}"] = float(np.mean(a.astype(float) - b))
            if k == "safe_final_success":
                row[f"wins_{k}"] = int(np.count_nonzero(a > b))
                row[f"losses_{k}"] = int(np.count_nonzero(a < b))


def _contrasts(rows, config, seed, scores):
    """Hold H, seed and trial fixed. Compare B only for the same policy and radius."""
    for b, radius in product(config["horizons"], config["pulses_mm"]):
        key = dict(seed=seed, kind="exact", B=b, geometry="standard", pulse_mm=radius)
        for name in PRIMARY.values():
            current = scores[b, radius, name]
            _compare(rows, key, *current, scores[0, None, "Continued BC"])
            if name != "CCIL-MS":
                _compare(rows, key, *current, scores[b, radius, "CCIL-MS"])
            for other in config["horizons"]:
                if other < b:
                    _, ref, fallback = scores[other, radius, name]
                    _compare(rows, key, *current, (f"{name} B={other}", ref, fallback))
        for left, right in (
            ("Constrained PATCH", "PATCH"),
            ("PATCH", "Direct"),
            ("Constrained PATCH", "Direct"),
            MATCHED,
        ):
            _compare(rows, key, *scores[b, radius, left], scores[b, radius, right])


def verified_policies(root, cfg, config, stages, seed, gate, tables, grids, pairs):
    """Audit the training cohort once and rescore each evaluation of that same fit."""
    base = root / pushing.base_id(seed)
    for groups, grid_cfg in grids.values():
        check_groups(groups, grid_cfg)
    with (
        np.load(base / "data.npz", allow_pickle=False) as data,
        np.load(root / "reference" / "data.npz", allow_pickle=False) as reference,
    ):
        if any(not np.array_equal(data[k], reference[k]) for k in ("x", "goal", "u")):
            raise ValueError(f"Different pushing demonstration for fit {seed}")
        if gate is not None:
            for groups, grid_cfg in grids.values():
                _check_prefixes(groups, reference, grid_cfg)
        expert, goal, commands = data["x"][0], data["goal"], data["u"][:1]
    pulses = config["pulses_mm"]
    banks = {r: read_json(base / bounds.bank_name(r)) for r in pulses}
    for bank in banks.values():
        pushing_jobs._check_bank(bank, cfg)
    for row in bounds.check_banks(banks, cfg["K"], ACTION_LIMIT, pulses=pulses):
        tables["pulses"].append(dict(seed=seed, **row))

    tasks = defaultdict(list)
    for stage in ("teacher", "student"):
        for task in stages[stage]:
            if task["seed"] == seed:
                tasks[stage, task["B"], task.get("pulse_mm")].append(task)
    for b, radius in [(0, None), *pairs]:
        audits, labels = {}, {}
        if radius is not None:
            audits, labels = bounded._teachers(
                root, cfg, config, tasks["teacher", b, radius], banks[radius], commands, tables
            )
        for task in tasks["student", b, radius]:
            folder, name = root / task["id"], task["policy"]
            ids, fallback = report._cohort(folder, task, audits)
            if radius is not None:
                expected = pushing_jobs.clean_targets(
                    name, labels[task["method"]], cfg, expert, commands[0]
                )
                bounded._check_rows(folder, ids, expected)
            for subdir, (groups, _) in grids.items():
                path = folder / subdir
                scores = report._scores(
                    path, name, groups, expert, goal, len(ids), fallback, pulse_mm=radius
                )
                if gate is not None:
                    _merge_passage(scores, pushing_paths.passage_scores(path, groups, gate))
                yield task, subdir, scores, len(ids), fallback


def _one_seed(root, cfg, config, stages, seed, gate, tables, writer):
    groups = read_json(root / pushing.base_id(seed) / "handoffs.json")
    pairs = product(config["horizons"], config["pulses_mm"])
    results = {}
    for task, _, scores, count, fallback in verified_policies(
        root, cfg, config, stages, seed, gate, tables, {"": (groups, cfg)}, pairs
    ):
        b, radius, name = task["B"], task.get("pulse_mm"), task["policy"]
        results[b, radius, name] = (name, scores, fallback)
        key = dict(seed=seed, B=b, pulse_mm=radius, policy=name, fallback=fallback)
        _trials(writer, groups, scores, key)
        for split, values in scores.items():
            tables["seeds"].append(
                dict(
                    **key,
                    kind=task["kind"],
                    geometry=task["geometry"],
                    labels=count,
                    split=split,
                    trials=len(values["success"]),
                    **{k: float(np.mean(v)) for k, v in values.items()},
                )
            )
    _contrasts(tables["paired"], config, seed, results)


def _text(tables, config):
    def show(value, fmt=".2f"):
        return "—" if value is None else format(value, fmt)

    passage = config["maneuver"] == "passage"
    target = "safe_final_success" if passage else "final_success"
    lines = [
        f"# Planar pushing · {config['maneuver']}",
        "",
        f"{config['profile']} · {len(config['seeds'])} fit(s) · exact dynamics · "
        f"H={config['prediction']} · K=4 · one demonstration",
        "",
        "Primary outcome on controlled handoffs is "
        + (
            "collision-free crossing with final pose success. Crossing requires the object's "
            "center to finish beyond the gate. Nonpositive clearance of the tool or object "
            "at any point counts as a collision, including the inherited prefix. "
            "These trials remain in the denominator."
            if passage
            else "final pose success."
        ),
        "Pose success requires position within 2 cm and orientation within 0.15 rad. "
        "Any counts a pose hit at any frame including the handoff. "
        "Each fit shares the same base, continued BC, pulse directions and evaluation trials "
        "across correction horizons B and training radii. "
        "Each method uses all accepted labels unless explicitly paired on shared IDs. "
        "Tables exclude empty cohorts that used continued BC. Operational CSV columns include them.",
        "",
        "| B | mm/s | Policy | "
        + ("Safe final % | Collision % | Crossed % | " if passage else "")
        + "Final pose % | Any pose % | BC fallbacks |",
        "|---:|---:|---|" + "---:|" * (6 if passage else 3),
    ]
    for row in tables["summary"]:
        if row["split"] == "controlled":
            extra = ""
            if passage:
                extra = "".join(f"{show(row[k + '_pct'])} | " for k in GATE_EVENTS)
            lines.append(
                f"| {row['B'] or '—'} | {row['pulse_mm'] or '—'} | {row['policy']} | {extra}"
                f"{show(row['final_success_pct'])} | {show(row['success_pct'])} | {row['fallbacks']} |"
            )
    lines += [
        "",
        "## Paired differences in the primary outcome",
        "",
        "Policy minus comparator in percentage points. Descriptive 95% Student t intervals "
        "use paired differences across fits. The shared pair uses the intersection of accepted "
        "proposals for constrained PATCH and CCIL-MS.",
        "",
        "| B | mm/s | Policy | Comparator | Difference (pp) | 95% interval | Fits |",
        "|---:|---:|---|---|---:|---|---:|",
    ]
    metric = "delta_" + target
    for row in tables["deltas"]:
        if row["split"] != "controlled":
            continue
        ci = "—"
        if row["fits"] >= 2:
            ci = f"[{row[metric + '_lo']:+.2f}, {row[metric + '_hi']:+.2f}]"
        lines.append(
            f"| {row['B']} | {row['pulse_mm']} | {row['policy']} | {row['comparator']} | "
            f"{show(row[metric + '_pp'], '+.2f')} | {ci} | {row['fits']} |"
        )
    lines += [
        "",
        "## Teacher coverage and cost",
        "",
        "Totals pool natural and assisted proposals across fits within each cell. "
        "Natural proposals repeat across radii. Mean time includes failures. Active counts "
        "accepted labels with at least one command component on a bound within B.",
        "",
        "| B | mm/s | Method | Accepted / attempted | Rescued / retried | Active | Seconds / attempt |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for b, radius, method in product(config["horizons"], config["pulses_mm"], PRIMARY):
        rows = [
            r
            for r in tables["coverage"]
            if (r["B"], r["pulse_mm"], r["method"], r["condition"]) == (b, radius, method, "pooled")
        ]
        attempted = sum(r["attempted"] for r in rows)
        accepted = sum(r["accepted"] for r in rows)
        seconds = sum(r["mean_solver_seconds"] * r["attempted"] for r in rows) / attempted
        rescue = active = "—"
        if method == "constrained":
            rescue = f"{sum(r['bounded_accepted'] for r in rows)} / {sum(r['bounded_attempted'] for r in rows)}"
            active = sum(r["accepted_with_active_bounds"] for r in rows)
        lines.append(
            f"| {b} | {radius} | {PRIMARY[method]} | {accepted} / {attempted} | "
            f"{rescue} | {active} | {seconds:.4g} |"
        )
    lines += [
        "",
        "[Contact replay](motion.html) · [Clipping](pulses.csv) · [Coverage](coverage.csv) · "
        "[Shared outcomes](overlap.csv) · [Rejections](rejections.csv)",
        "",
        "[Rates](summary.csv) · [Differences](deltas.csv) · [By fit](seeds.csv) · "
        "[Paired by fit](paired.csv) · [Trial events](trials.csv)",
        "",
        "Fit-level CSV rates are fractions. Join trials by seed, group and row within this plan.",
        "",
    ]
    return "\n".join(lines)


def _movies(root, config, tasks, logger, gate):
    seed = config["seeds"][0]
    group, i, expert, goal = pushing_windows.contact_trial(root, seed)
    folders = {
        (t["B"], t.get("pulse_mm"), t["policy"]): root / t["id"] for t in tasks if t["seed"] == seed
    }
    for b, radius in product(config["horizons"], config["pulses_mm"]):
        tracks = {"Expert": expert}
        for name in ("Continued BC", *PRIMARY.values()):
            folder = folders[0, None, name] if name == "Continued BC" else folders[b, radius, name]
            suffix = " (BC)" if read_json(folder / "cohort.json")["fallback"] else ""
            with np.load(folder / f"eval-{group}.npz", allow_pickle=False) as clip:
                tracks[name + suffix] = clip["x"][i]
        logger.movie(f"contact-b{b}-r{radius:03d}-s{seed}", tracks, goal=goal, dt=DT, gate=gate)


def _log(logger, tables):
    """Mirror controlled rates and pooled costs. All splits and teacher pairs remain on disk."""
    for name in ("summary", "deltas", "pulses", "coverage", "overlap"):
        for r in tables[name]:
            if (
                r.get("split", "controlled") != "controlled"
                or r.get("condition", "pooled") != "pooled"
            ):
                continue
            if name == "overlap" and r["comparator"] != "shooting":
                continue
            code = name
            if r.get("B"):
                code += f"/b{r['B']}"
            code += f"/r{r['pulse_mm']:03d}" if r["pulse_mm"] else "/shared"
            if "seed" in r:
                code += f"/s{r['seed']}"
            if "method" in r:
                code += f"/{r['condition']}/{r['method']}"
            if "policy" in r:
                code += "/" + r["policy"]
            if "comparator" in r:
                code += "-vs-" + r["comparator"]
            logger.metrics(code, r)


def run(root, config, task):
    out = root / task["id"]
    cfg = pushing.settings(config)
    stages = {s["name"]: s["tasks"] for s in pushing.graph(config)}
    tables = defaultdict(list)
    gate = None
    events = ("success", "final_success")
    if config["maneuver"] == "passage":
        gate = read_json(root / "reference" / "gate.json")
        cfg["gate"] = gate
        events += GATE_EVENTS
    fields = (
        "seed",
        "B",
        "pulse_mm",
        "policy",
        "fallback",
        "group",
        "row",
        "handoff_step",
        "split",
        "phase",
        "draw",
        "dx",
        "dy",
        *events,
    )
    if gate is not None:
        fields += ("clearance_m", *PREFIX)
    with atomic(out / "trials.csv") as temp, temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for seed in config["seeds"]:
            _one_seed(root, cfg, config, stages, seed, gate, tables, writer)
    for source, dest in (("seeds", "summary"), ("paired", "deltas")):
        tables[dest] = list(
            report._summary(
                tables[source], config["seeds"], source == "paired", success_fields=events
            )
        )
    for name, rows in tables.items():
        if name == "rejections" and not rows:
            write_text(
                out / "rejections.csv",
                "seed,pulse_mm,condition,B,method,reason,rejected,bounded_rejected\n",
            )
        else:
            write_csv(out / f"{name}.csv", rows)
    write_text(out / "report.md", _text(tables, config))
    group = pushing.tracking_group(config)
    info = dict(
        cells={"report": {"kind": "report"}},
        cfg=cfg,
        seed=config["seeds"][0],
        profile=config["profile"],
        settings=config,
        run_name=f"{group}-report",
    )
    (out / "metrics.jsonl").unlink(missing_ok=True)
    with telemetry.session(config["wandb"], "pushing", out, group, "report", info) as logger:
        _log(logger, tables)
        _movies(root, config, stages["student"], logger, gate)
        write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))
