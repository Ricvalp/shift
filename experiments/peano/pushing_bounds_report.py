"""Reconcile saved evidence for the three-radius constrained pushing study."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from experiments.pushing_horizons.design import check_groups
from rechunk.io import read_json, write_csv, write_text
from rechunk.recovery import telemetry
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.pushing import ACTION_LIMIT, DT

from . import pushing, pushing_coverage, pushing_jobs, pushing_windows
from . import pushing_bounds as bounds
from . import pushing_report as report


def _check_rows(folder, ids, accepted):
    path = folder / "windows.npz"
    if not ids:
        if path.exists():
            raise ValueError(f"Unexpected corrective rows in {folder}")
        return
    with np.load(path, allow_pickle=False) as rows:
        if not np.array_equal(rows["ids"], ids) or any(
            not np.array_equal(rows[key], [accepted[i][field] for i in ids])
            for key, field in (("x", "query"), ("u", "actions"))
        ):
            raise ValueError(f"Changed training examples at {folder}")


def _teachers(root, cfg, config, tasks, bank, commands, tables):
    """Check all decisions, including the rejections, against their own prefix bank."""
    seed, radius = tasks[0]["seed"], tasks[0]["pulse_mm"]
    audits = report._audits(root, tasks, bank)
    b = tasks[0]["B"]
    subcfg = dict(cfg, B=b, pulse_mm=radius, train_pulse=radius / 1000, geometry="standard")
    labels = {}
    for method, owner in {t["method"]: t for t in tasks}.items():
        rows = audits[owner["kind"], owner["B"], owner["geometry"], method]
        labels[method] = pushing_jobs._labels(
            root, config, owner, subcfg, {"u": commands}, bank, method, audit=rows
        )
    horizon = b if config.get("maneuver") else None
    for table, rows in pushing_coverage.summarize(seed, radius, audits, horizon=horizon).items():
        tables[table].extend(rows)
    for left, right in combinations(labels.values(), 2):
        for i in left.keys() & right.keys():
            if not np.allclose(left[i]["query"], right[i]["query"], rtol=0, atol=1e-12):
                raise ValueError(f"Unpaired query for proposal {i}")
    for i, original in labels["lift"].items():
        if not np.allclose(
            original["actions"], labels["constrained"][i]["actions"], rtol=0, atol=1e-10
        ):
            raise ValueError(f"Constrained PATCH changed an ordinary correction for {i}")
    return audits, labels


def _compare(tables, seed, result):
    def compare(radius, policy, reference):
        key = dict(seed=seed, kind="exact", B=16, geometry="standard", pulse_mm=radius)
        _, scores, fallback = result[radius, policy]
        report._compare(tables["paired"], key, policy, scores, fallback, reference)

    for radius in bounds.PULSES:
        for name in bounds.PRIMARY.values():
            compare(radius, name, result[None, "Continued BC"])
            if radius != bounds.PULSES[0]:
                original, scores, fallback = result[bounds.PULSES[0], name]
                compare(radius, name, (f"{original} at {bounds.PULSES[0]} mm/s", scores, fallback))
        for names in (bounds.PRIMARY, bounds.EQUAL):
            for m, n in (
                ("constrained", "shooting"),
                ("constrained", "lift"),
                ("lift", "shooting"),
            ):
                compare(radius, names[m], result[radius, names[n]])
        for left, right in bounds.MATCHED.values():
            compare(radius, left, result[radius, right])


def _one_seed(root, cfg, config, stages, seed, tables):
    base = root / pushing.base_id(seed)
    groups = read_json(base / "handoffs.json")
    check_groups(groups, cfg)
    with np.load(base / "data.npz", allow_pickle=False) as data:
        expert, goal, commands = data["x"][0], data["goal"], data["u"][:1]
    banks = {r: read_json(base / bounds.bank_name(r)) for r in bounds.PULSES}
    for bank in banks.values():
        pushing_jobs._check_bank(bank, cfg)
    for row in bounds.check_banks(banks, cfg["K"], ACTION_LIMIT):
        tables["pulses"].append(dict(seed=seed, **row))

    result = {}
    for radius in (None, *bounds.PULSES):
        audits, labels = {}, {}
        if radius is not None:
            tasks = [t for t in stages["teacher"] if t["seed"] == seed and t["pulse_mm"] == radius]
            audits, labels = _teachers(root, cfg, config, tasks, banks[radius], commands, tables)
        for task in stages["student"]:
            if task["seed"] != seed or task.get("pulse_mm") != radius:
                continue
            folder, name = root / task["id"], task["policy"]
            ids, fallback = report._cohort(folder, task, audits)
            if radius is not None:
                _check_rows(folder, ids, labels[task["method"]])
            scores = report._scores(
                folder, name, groups, expert, goal, len(ids), fallback, pulse_mm=radius
            )
            result[radius, name] = (name, scores, fallback)
            for split, values in scores.items():
                tables["seeds"].append(
                    dict(
                        seed=seed,
                        kind=task["kind"],
                        B=task["B"],
                        geometry=task["geometry"],
                        pulse_mm=radius,
                        policy=name,
                        split=split,
                        labels=len(ids),
                        fallback=fallback,
                        trials=len(values["success"]),
                        **{k: float(np.mean(v)) for k, v in values.items()},
                    )
                )
    _compare(tables, seed, result)


def _text(tables, config):
    def show(value, fmt=".2f"):
        return "—" if value is None else format(value, fmt)

    lines = [
        "# Constrained planar pushing",
        "",
        f"{config['profile']} · {len(config['seeds'])} fit(s) · one demo · exact · B=H=16 · K=4",
        "",
        (
            "Primary outcome is final controlled success within 2 cm and 0.15 rad. "
            "All radii use the same test handoffs within a fit. "
            "The base and continued BC controls are shared. Empty pools fall back to continued BC. "
            "The tables exclude those fits and the operational CSV columns include them."
        ),
        "",
        "| Training radius (mm/s) | Policy | Final % | Any % | BC fallbacks |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in tables["summary"]:
        if row["split"] == "controlled" and row["policy"] in (
            *report.SHARED,
            *bounds.PRIMARY.values(),
        ):
            lines.append(
                f"| {row['pulse_mm'] or '—'} | {row['policy']} | "
                f"{show(row['final_success_pct'])} | "
                f"{show(row['success_pct'])} | {row['fallbacks']} |"
            )
    lines.extend(
        [
            "",
            "## Paired final success",
            "",
            (
                "Policy minus comparator in percentage points. Descriptive 95% Student t "
                "intervals use paired fit differences. Shared rows use common IDs. Equal rows "
                "use the smallest pool size across all three teachers. All radii reuse the "
                "same draws."
            ),
            "",
            "| Radius (mm/s) | Policy | Comparator | Difference (pp) | 95% interval | Fits |",
            "|---:|---|---|---:|---|---:|",
        ]
    )
    for row in tables["deltas"]:
        if row["split"] == "controlled":
            ci = "—"
            if row["fits"] >= 2:
                ci = f"[{row['delta_final_success_lo']:+.2f}, {row['delta_final_success_hi']:+.2f}]"
            lines.append(
                f"| {row['pulse_mm']} | {row['policy']} | {row['comparator']} | "
                f"{show(row['delta_final_success_pp'], '+.2f')} | {ci} | {row['fits']} |"
            )
    lines.extend(
        [
            "",
            "## Assisted training prefixes",
            "",
            (
                "Counts sum over fits. A retry starts only after ordinary PATCH stops at a "
                "velocity bound. The last column counts accepted corrections with at least "
                "one active command component. Natural prefixes repeat across radii and "
                "appear separately in the CSVs."
            ),
            "",
            "| Radius (mm/s) | Method | Accepted / attempted | Rescued / retried | Active |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for radius in bounds.PULSES:
        for method, name in bounds.PRIMARY.items():
            rows = [
                r
                for r in tables["coverage"]
                if r["pulse_mm"] == radius
                and r["method"] == method
                and r["condition"] == "assisted"
            ]
            totals = {
                k: sum(r[k] or 0 for r in rows)
                for k in (
                    "attempted",
                    "accepted",
                    "bounded_accepted",
                    "bounded_attempted",
                    "accepted_with_active_bounds",
                )
            }
            retry = active = "—"
            if method == "constrained":
                retry = f"{totals['bounded_accepted']} / {totals['bounded_attempted']}"
                active = totals["accepted_with_active_bounds"]
            lines.append(
                f"| {radius} | {name} | {totals['accepted']} / {totals['attempted']} "
                f"| {retry} | {active} |"
            )
    lines.extend(
        [
            "",
            (
                "[Contact replay](motion.html) · [Pulse clipping](pulses.csv) · "
                "[Coverage](coverage.csv) · [Shared outcomes](overlap.csv) · "
                "[Rejections](rejections.csv)"
            ),
            "",
            (
                "[Success rates](summary.csv) · [Differences](deltas.csv) · [By fit](seeds.csv) · "
                "[Paired trials by fit](paired.csv)"
            ),
            "",
            "Per-fit CSVs use fractions. All radii share one development reference.",
            "",
        ]
    )
    return "\n".join(lines)


def _movies(root, tasks, seed, logger):
    group, i, expert, goal = pushing_windows.contact_trial(root, seed)
    for radius in bounds.PULSES:
        tracks = {"Expert": expert}
        for t in tasks:
            name = t["policy"]
            if (
                t["seed"] != seed
                or t.get("pulse_mm") != radius
                or name not in bounds.PRIMARY.values()
            ):
                continue
            folder = root / t["id"]
            suffix = " (BC)" if read_json(folder / "cohort.json")["fallback"] else ""
            with np.load(folder / f"eval-{group}.npz", allow_pickle=False) as clip:
                tracks[name + suffix] = clip["x"][i]
        logger.movie(f"contact-r{radius:03d}-s{seed}", tracks, goal=goal, dt=DT)


def run(root, config, task):
    out = root / task["id"]
    cfg = pushing.settings(config)
    stages = {s["name"]: s["tasks"] for s in pushing.graph(config)}
    tables = defaultdict(list)
    for seed in config["seeds"]:
        _one_seed(root, cfg, config, stages, seed, tables)
    tables["summary"] = list(report._summary(tables["seeds"], config["seeds"]))
    tables["deltas"] = list(report._summary(tables["paired"], config["seeds"], True))
    for name, rows in tables.items():
        if name == "rejections" and not rows:
            write_text(
                out / "rejections.csv",
                "seed,pulse_mm,condition,method,reason,rejected,bounded_rejected\n",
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
    )
    (out / "metrics.jsonl").unlink(missing_ok=True)
    with telemetry.session(config["wandb"], "pushing", out, group, "report", info) as logger:
        for name in ("summary", "deltas"):
            for r in tables[name]:
                if r["split"] == "controlled":
                    scope = f"r{r['pulse_mm']:03d}" if r["pulse_mm"] else "shared"
                    code = f"{name}/{scope}/{r['policy']}"
                    if "comparator" in r:
                        code += "-vs-" + r["comparator"]
                    logger.metrics(code, r)
        for name in ("pulses", "coverage", "overlap"):
            for r in tables[name]:
                code = f"{name}/r{r['pulse_mm']:03d}/s{r['seed']}"
                if name != "pulses":
                    code += f"/{r['condition']}/{r['method']}"
                if "comparator" in r:
                    code += "-vs-" + r["comparator"]
                logger.metrics(code, r)
        _movies(root, stages["student"], config["seeds"][0], logger)
        write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))
