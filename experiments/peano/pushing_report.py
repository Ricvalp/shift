"""Re-score saved trajectories and compare policies on paired handoffs and fit seeds."""

import csv
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from experiments.pushing_horizons.design import check_groups
from experiments.pushing_horizons.metrics import METRICS, paired, score
from rechunk.io import read_json, write_csv, write_text
from rechunk.recovery import telemetry
from rechunk.recovery.pushing import ACTION_LIMIT
from rechunk.recovery.pushing_comparison import teacher_comparison

from . import pushing, pushing_bounds, pushing_windows

NAMES = {
    "ReCHUNK": "PATCH",
    "Shooting": "CCIL-MS",
    "Matched shooting": "Matched CCIL-MS",
    "Paired lift": "PATCH paired with Direct",
    "Paired direct": "Matched Direct",
}
SHARED = ("Base", "Continued BC")


def _bool(value):
    if value not in ("True", "False"):
        raise ValueError(f"Invalid event {value!r}")
    return value == "True"


def _number(row, field):
    value = float(row[field])
    if not np.isfinite(value):
        raise ValueError(f"Invalid {field}")
    return value


def _audits(root, tasks, bank):
    groups = defaultdict(dict)
    for task in tasks:
        key = (task["kind"], task["B"], task["geometry"], task["method"])
        with (root / task["id"] / "physical.csv").open() as f:
            for row in csv.DictReader(f):
                i = int(row["id"])
                if (
                    not 0 <= i < len(bank)
                    or i in groups[key]
                    or row["method"] != key[-1]
                    or row["condition"] != bank[i]["condition"]
                    or int(row["time"]) != bank[i]["time"]
                    or ("pulse_mm" in task and int(row["pulse_mm"]) != task["pulse_mm"])
                ):
                    raise ValueError(f"Incorrect or duplicate teacher proposal {i} for {key}")
                for field in ("accepted", "improved_at_k", "helped"):
                    row[field] = _bool(row[field])
                for field in (
                    "solver_seconds",
                    "model_calls",
                    "derivative_calls",
                    "handoff_benefit",
                    "end_benefit",
                    "handoff_translation_benefit_m",
                    "end_translation_benefit_m",
                    "handoff_rotation_benefit_rad",
                    "end_rotation_benefit_rad",
                ):
                    row[field] = _number(row, field)
                groups[key][i] = row
    if len(groups) != len({(t["kind"], t["B"], t["geometry"], t["method"]) for t in tasks}):
        raise ValueError("Missing teacher shards")
    if any(set(g) != set(range(len(bank))) for g in groups.values()):
        raise ValueError("Incomplete teacher audit")
    return groups


def _cohort(folder, task, audits):
    """Check all, matched and copied support against the actual accepted proposals."""
    cohort = read_json(folder / "cohort.json")
    policy = task["policy"]
    methods = pushing._required(task["method"], policy)
    accepted = {}
    for m in methods:
        geom = task["geometry"] if m in ("lift", "direct") else "standard"
        rows = audits[task["kind"], task["B"], geom, m]
        accepted[m] = {i for i, row in rows.items() if row["accepted"]}
    if "pulse_mm" in task:
        ids = pushing_bounds.select_ids(task, accepted)
    else:
        ids = sorted(set.intersection(*accepted.values())) if accepted else []
    fallback = bool(methods and not ids)
    expected = {"policy": policy, "ids": ids, "fallback": fallback}
    if "pulse_mm" in task:
        expected["pulse_mm"] = task["pulse_mm"]
    if "supervision" in task:
        expected.update(supervision=task["supervision"], windows=2 * len(ids))
    if cohort != expected:
        raise ValueError(f"Changed training cohort at {folder}")
    return ids, fallback


def _scores(folder, policy, groups, expert, goal, count, fallback, mode=None, *, pulse_mm=None):
    """Check row identity, handoff states and success labels against every archived trace."""
    splits = defaultdict(list)
    with (folder / "evaluation.csv").open() as f:
        saved = csv.DictReader(f)
        for group, (phase, q, rows) in enumerate(groups):
            with np.load(folder / f"eval-{group}.npz", allow_pickle=False) as archive:
                x = archive["x"]
                u = archive["u"]
                if (
                    u.shape != (len(rows), len(expert) - q - 1, 2)
                    or not np.isfinite(u).all()
                    or np.max(np.abs(u)) > ACTION_LIMIT
                ):
                    raise ValueError(f"Invalid command archive in {folder}")
                if not np.array_equal(archive["goal"], goal) or not np.array_equal(
                    x[:, 0], np.array([r["state"] for r in rows])
                ):
                    raise ValueError(f"Mismatched handoff or goal in {folder}")
            scores = score(x, expert[q:], goal)
            for i, row in enumerate(rows):
                s = next(saved, None)
                if (
                    not s
                    or (int(s["group"]), int(s["row"]), int(s["handoff_step"])) != (group, i, q)
                    or s["policy"] != policy
                    or s.get("pulse_mm") != (None if pulse_mm is None else str(pulse_mm))
                    or s.get("supervision") != mode
                    or s["type"] != row["type"]
                    or s["phase"] != row["phase"]
                    or int(s["draw"]) != row["draw"]
                    or any(
                        (float(s[key]) if s.get(key) else None) != row.get(key)
                        for key in ("dx", "dy")
                    )
                    or int(s["distinct_labels"]) != count
                    or _bool(s["fallback"]) != fallback
                    or any(_bool(s[k]) != scores[k][i] for k in ("success", "final_success"))
                ):
                    raise ValueError(f"Inconsistent evaluation at {folder}, group {group}, row {i}")
            for split in sorted({r["type"] for r in rows}):
                mask = [r["type"] == split for r in rows]
                part = {k: scores[k][mask] for k in METRICS}
                splits[split].append(part)
                if split == "controlled":
                    splits[phase].append(part)
        if next(saved, None) is not None:
            raise ValueError(f"Unexpected trials at {folder}")
    return {
        label: {k: np.concatenate([v[k] for v in group]) for k in METRICS}
        for label, group in splits.items()
    }


def _compare(rows, key, policy, scores, fallback, reference):
    other, other_scores, other_fallback = reference
    for split, values in scores.items():
        rows.append(
            dict(
                **key,
                policy=policy,
                comparator=other,
                split=split,
                trials=len(values["success"]),
                fallback=fallback or other_fallback,
                **paired(values, other_scores[split]),
            )
        )


def _one_seed(root, cfg, stages, seed, tables, config):
    shooting_horizon = config.get("shooting_horizon")
    base = root / pushing.base_id(seed)
    bank = read_json(base / "proposals.json")
    groups = read_json(base / "handoffs.json")
    check_groups(groups, cfg)
    with np.load(base / "data.npz", allow_pickle=False) as data:
        expert, goal = data["x"][0], data["goal"]
        if config.get("intermediate"):
            commands = data["u"][:1]
    audits = _audits(root, [t for t in stages["teacher"] if t["seed"] == seed], bank)
    for (kind, b, geom, m), a in audits.items():
        if config.get("intermediate"):
            tables["eligibility"].append(
                {
                    "seed": seed,
                    "kind": kind,
                    "B": b,
                    "geometry": geom,
                    "method": m,
                    "proposals": len(a),
                    "extended_suffix_rejections": sum(
                        r["reason"] == "extended_suffix" for r in a.values()
                    ),
                    "accepted": sum(r["accepted"] for r in a.values()),
                }
            )
        if m != "lift":
            continue
        shot = audits[kind, b, "standard", "shooting"]
        for row in teacher_comparison([*a.values(), *shot.values()]):
            tables["teachers"].append(dict(seed=seed, kind=kind, B=b, geometry=geom, **row))

    result, labels = {}, {}
    for task in stages["student"]:
        if task["seed"] != seed:
            continue
        folder = root / task["id"]
        kind, b, geom, policy = (task[k] for k in ("kind", "B", "geometry", "policy"))
        ids, fallback = _cohort(folder, task, audits)
        count = len(ids)
        mode = task.get("supervision", "single")
        if "supervision" in task:
            from .pushing_jobs import _labels

            key = (kind, b, geom, task["method"])
            if key not in labels:
                # Read each teacher's decisions once per seed, independently of training.
                subcfg = dict(cfg, B=b, geometry=geom)
                labels[key] = _labels(
                    root, config, task, subcfg, {"u": commands}, bank, task["method"]
                )
                accepted = {i for i, a in audits[key].items() if a["accepted"]}
                if labels[key].keys() != accepted:
                    raise ValueError(f"Teacher journal and audit disagree for {key}")
            pushing_windows.check_rows(
                folder, mode, ids, labels[key], commands[0], cfg["K"], b, cfg["H"]
            )
        scores = _scores(
            folder, policy, groups, expert, goal, count, fallback, task.get("supervision")
        )
        result[kind, b, geom, policy, mode] = (policy, scores, fallback)
        for split, values in scores.items():
            tables["seeds"].append(
                dict(
                    seed=seed,
                    kind=kind,
                    B=b,
                    geometry=geom,
                    policy=policy,
                    **({"supervision": mode} if config.get("intermediate") else {}),
                    split=split,
                    labels=count,
                    fallback=fallback,
                    trials=len(values["success"]),
                    **{k: float(np.mean(v)) for k, v in values.items()},
                )
            )

    for (kind, b, geom, policy, mode), (_, scores, fallback) in result.items():
        if policy in SHARED:
            continue
        refs = [result["shared", 0, "standard", "Continued BC", "single"]]
        if policy == "ReCHUNK":
            refs.extend(
                [
                    result[kind, b, "standard", "Shooting", mode],
                    result[kind, b, geom, "Direct", mode],
                    result[kind, b, "standard", "Fixed", mode],
                ]
            )
            if geom != "standard" and (kind, b, "standard", policy, mode) in result:
                _, reference, flagged = result[kind, b, "standard", policy, mode]
                refs.append(("Standard PATCH", reference, flagged))
            if shooting_horizon is not None and shooting_horizon != b:
                _, reference, flagged = result[kind, shooting_horizon, "standard", "Shooting", mode]
                refs.append((f"Shooting B={shooting_horizon}", reference, flagged))
        if policy == "Matched PATCH":
            refs.append(result[kind, b, geom, "Matched shooting", mode])
        if policy == "Paired lift":
            refs.append(result[kind, b, geom, "Paired direct", mode])
        key = {"seed": seed, "kind": kind, "B": b, "geometry": geom}
        if config.get("intermediate"):
            key["supervision"] = mode
        for other in refs:
            _compare(tables["paired"], key, policy, scores, fallback, other)


def _summary(
    rows, seeds, contrast=False, *, effects=False, success_fields=("final_success", "success")
):
    """Equal weight per fit. Keep controls once and flag every empty-pool fallback."""
    from scipy.stats import t

    fields = ["kind", "B", "geometry"]
    if rows and "pulse_mm" in rows[0]:
        fields.append("pulse_mm")
    if effects:
        contrast = True
        fields.extend(("pool", "effect", "split"))
    else:
        fields.append("policy")
        if rows and "supervision" in rows[0]:
            fields.append("supervision")
        fields.append("split")
        if contrast:
            fields.append("comparator")
    by_key = defaultdict(list)
    for r in rows:
        by_key[tuple(r[k] for k in fields)].append(r)
    for key, group in by_key.items():
        if (
            sorted(r["seed"] for r in group) != sorted(seeds)
            or len({r["trials"] for r in group}) != 1
        ):
            raise ValueError(f"Unpaired seed set for {key}")
        active = [r for r in group if not r["fallback"]]
        row = dict(
            zip(fields, key, strict=True),
            fits=len(active),
            trials_per_fit=group[0]["trials"],
            fallbacks=len(group) - len(active),
            excluded_seeds=[r["seed"] for r in group if r["fallback"]],
        )
        for field in success_fields:
            name = ("delta_" if contrast else "") + field
            key_name = name + ("_pp" if contrast else "_pct")
            row["operational_" + key_name] = mean(100 * r[name] for r in group)
            values = [100 * r[name] for r in active]
            if not values:
                row[key_name] = None
                continue
            avg = mean(values)
            row[key_name] = avg
            if len(values) > 1:
                sd = stdev(values)
                width = float(t.ppf(0.975, len(values) - 1)) * sd / np.sqrt(len(values))
                row.update({name + "_sd": sd, name + "_lo": avg - width, name + "_hi": avg + width})
        yield row


def _text(config, summary, deltas, effects=(), eligibility=()):
    def show(value, fmt=".2f"):
        return "—" if value is None else format(value, fmt)

    def interval(row):
        if row["fits"] < 2:
            return "—"
        return f"[{row['delta_final_success_lo']:+.2f}, {row['delta_final_success_hi']:+.2f}]"

    def label_mode(row):
        return " · " + row["supervision"] if row.get("supervision") in pushing.WINDOWS else ""

    out = [
        "# Differentiable planar pushing",
        "",
        f"{config['profile']} · {len(config['seeds'])} fit(s) · "
        + ("held-out offsets with zero control" if config["confirm"] else "original offsets"),
        "",
        (
            "Final success requires position within 2 cm and orientation within 0.15 rad in the last frame. "
            "Each available fit has equal weight. The BC and base controls are shared across comparisons. "
            "The tables exclude fits that fell back to BC. The operational columns in the CSVs include them."
        ),
        "",
        "| Dynamics | B | Geometry | Policy | Final % | Any % | BC fallbacks |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for row in summary:
        if row["split"] == "controlled":
            label = NAMES.get(row["policy"], row["policy"]) + label_mode(row)
            out.append(
                f"| {row['kind']} | {row['B'] or '—'} | {row['geometry']} | {label} | "
                f"{show(row['final_success_pct'])} | {show(row['success_pct'])} | {row['fallbacks']} |"
            )
    out.extend(
        [
            "",
            "## Paired final success against CCIL-MS",
            "",
            (
                "Percentage points, with descriptive 95% Student t intervals across fit differences. "
                "All fits share one reference. An empty label pool uses continued BC. "
                "Any comparison with a fallback is flagged and cannot establish label quality."
            ),
            "",
            "| Dynamics | PATCH B | CCIL-MS B | Geometry | Training starts | Difference | Interval | Valid pairs |",
            "|---|---:|---:|---|---|---:|---|---:|",
        ]
    )
    for row in deltas:
        comparator = row["comparator"]
        independent = comparator.startswith("Shooting B=")
        if row["split"] == "controlled" and (
            independent or comparator in ("Shooting", "Matched shooting")
        ):
            pool = "shared" if row["policy"] == "Matched PATCH" else "all"
            pool += label_mode(row)
            shot = config["shooting_horizon"] if independent else row["B"]
            out.append(
                f"| {row['kind']} | {row['B']} | {shot} | {row['geometry']} | {pool} | "
                f"{show(row['delta_final_success_pp'], '+.2f')} | {interval(row)} | "
                f"{row['fits']}/{len(config['seeds'])} |"
            )
    if effects:
        out.extend(
            [
                "",
                "## Effect of teaching the next replan",
                "",
                (
                    "Repeat uses the initial correction for both halves of the augmented batch. "
                    "Intermediate uses the state after four corrected commands for the second half. "
                    "Each gain is intermediate minus repeat in final success percentage points. "
                    "The interaction is the PATCH gain minus the CCIL-MS gain within each fit. "
                    "A positive interaction alone does not establish a higher final success rate."
                ),
                "",
                "| Dynamics | B | Training starts | Effect | Gain (pp) | 95% interval | Valid fits |",
                "|---|---:|---|---|---:|---|---:|",
            ]
        )
        for r in effects:
            if r["split"] == "controlled":
                out.append(
                    f"| {r['kind']} | {r['B']} | {r['pool']} | {r['effect']} | "
                    f"{show(r['delta_final_success_pp'], '+.2f')} | {interval(r)} | "
                    f"{r['fits']}/{len(config['seeds'])} |"
                )
        out.extend(
            [
                "",
                (
                    "[Effects](effects.csv) · [Effects by fit](effects_by_seed.csv) · "
                    "[Paired contact replay](motion.html)"
                ),
                "",
                "## Eligible corrections",
                "",
                (
                    "Both arms require the extra four expert commands to pass the suffix check. "
                    "These counts sum over fits. [Eligibility by fit](eligibility.csv)"
                ),
                "",
                "| Dynamics | B | Teacher | Attempted | Rejected by extra check | Accepted |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        totals = defaultdict(list)
        for r in eligibility:
            totals[r["kind"], r["B"], r["method"]].append(r)
        for (kind, b, method), rows in totals.items():
            name = pushing.PRIMARY[method]
            out.append(
                f"| {kind} | {b} | {NAMES.get(name, name)} | {sum(r['proposals'] for r in rows)} | "
                f"{sum(r['extended_suffix_rejections'] for r in rows)} | {sum(r['accepted'] for r in rows)} |"
            )
    out.extend(
        [
            "",
            (
                "[Scores](summary.csv) · [Paired differences](deltas.csv) · "
                "[Per fit](seeds.csv) · [Paired trials per fit](paired.csv) · [Teacher audits](teachers.csv)"
            ),
            "",
            (
                "Per-fit CSVs give rates as fractions. Summary rates are percentages. "
                "Aggregate differences are percentage points. Zero-offset, natural-handoff and reset trials "
                "use the archived evaluation definitions. The full phase grid is the primary population."
            ),
            "",
        ]
    )
    return "\n".join(out)


def run(root, config, task):
    if "pulses_mm" in config:
        from . import pushing_bounds_report

        return pushing_bounds_report.run(root, config, task)
    out = root / task["id"]
    cfg = pushing.settings(config)
    stages = {s["name"]: s["tasks"] for s in pushing.graph(config)}
    tables = {"teachers": [], "seeds": [], "paired": []}
    if config.get("intermediate"):
        tables["eligibility"] = []
    for seed in config["seeds"]:
        _one_seed(root, cfg, stages, seed, tables, config)
    tables["summary"] = list(_summary(tables["seeds"], config["seeds"]))
    tables["deltas"] = list(_summary(tables["paired"], config["seeds"], True))
    if config.get("intermediate"):
        tables["effects_by_seed"] = list(pushing_windows.effects(tables["seeds"]))
        tables["effects"] = list(_summary(tables["effects_by_seed"], config["seeds"], effects=True))
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    write_text(
        out / "report.md",
        _text(
            config,
            tables["summary"],
            tables["deltas"],
            tables.get("effects"),
            tables.get("eligibility"),
        ),
    )
    group = pushing.tracking_group(config)
    info = {
        "cells": {"report": {"kind": "report"}},
        "cfg": cfg,
        "seed": config["seeds"][0],
        "profile": config["profile"],
        "settings": config,
    }
    (out / "metrics.jsonl").unlink(missing_ok=True)
    with telemetry.session(config["wandb"], "pushing", out, group, "report", info) as logger:
        for name in ("summary", "deltas"):
            for r in tables[name]:
                if r["split"] == "controlled":
                    code = f"{name}/{r['kind']}/b{r['B']}/{r['geometry']}/{r['policy']}"
                    if r.get("supervision") in pushing.WINDOWS:
                        code += "/" + r["supervision"]
                    if "comparator" in r:
                        code += "-vs-" + r["comparator"]
                    logger.metrics(code, r)
        for r in tables["teachers"]:
            if r["condition"] == "pooled":
                # Pooled across proposal types within a fit, still one record per seed.
                code = f"teacher/{r['kind']}/b{r['B']}/{r['geometry']}/{r['pool']}/s{r['seed']}"
                logger.metrics(code, r)
        if config.get("intermediate"):
            from rechunk.recovery.gallery import write_gallery

            for r in tables["eligibility"]:
                logger.metrics(f"eligibility/{r['kind']}/b{r['B']}/{r['method']}/s{r['seed']}", r)
            for r in tables["effects"]:
                if r["split"] == "controlled":
                    logger.metrics(f"effects/{r['kind']}/b{r['B']}/{r['pool']}/{r['effect']}", r)
            pushing_windows.movies(root, config, stages["student"], logger)
            write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))
