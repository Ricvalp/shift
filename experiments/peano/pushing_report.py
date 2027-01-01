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

from . import pushing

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
    sets = []
    for m in methods:
        geom = task["geometry"] if m in ("lift", "direct") else "standard"
        rows = audits[task["kind"], task["B"], geom, m]
        sets.append({i for i, row in rows.items() if row["accepted"]})
    ids = sorted(set.intersection(*sets)) if sets else []
    fallback = bool(methods and not ids)
    if cohort != {"policy": policy, "ids": ids, "fallback": fallback}:
        raise ValueError(f"Changed training cohort at {folder}")
    return len(ids), fallback


def _scores(folder, policy, groups, expert, goal, count, fallback):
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


def _one_seed(root, cfg, stages, seed, tables, shooting_horizon=None):
    base = root / pushing.base_id(seed)
    bank = read_json(base / "proposals.json")
    groups = read_json(base / "handoffs.json")
    check_groups(groups, cfg)
    with np.load(base / "data.npz", allow_pickle=False) as data:
        expert, goal = data["x"][0], data["goal"]
    audits = _audits(root, [t for t in stages["teacher"] if t["seed"] == seed], bank)
    for (kind, b, geom, m), a in audits.items():
        if m != "lift":
            continue
        shot = audits[kind, b, "standard", "shooting"]
        for row in teacher_comparison([*a.values(), *shot.values()]):
            tables["teachers"].append(dict(seed=seed, kind=kind, B=b, geometry=geom, **row))

    result = {}
    for task in stages["student"]:
        if task["seed"] != seed:
            continue
        folder = root / task["id"]
        kind, b, geom, policy = (task[k] for k in ("kind", "B", "geometry", "policy"))
        count, fallback = _cohort(folder, task, audits)
        scores = _scores(folder, policy, groups, expert, goal, count, fallback)
        result[kind, b, geom, policy] = (policy, scores, fallback)
        for split, values in scores.items():
            tables["seeds"].append(
                dict(
                    seed=seed,
                    kind=kind,
                    B=b,
                    geometry=geom,
                    policy=policy,
                    split=split,
                    labels=count,
                    fallback=fallback,
                    trials=len(values["success"]),
                    **{k: float(np.mean(v)) for k, v in values.items()},
                )
            )

    for (kind, b, geom, policy), (_, scores, fallback) in result.items():
        if policy in SHARED:
            continue
        refs = [result["shared", 0, "standard", "Continued BC"]]
        if policy == "ReCHUNK":
            refs.extend(
                [
                    result[kind, b, "standard", "Shooting"],
                    result[kind, b, geom, "Direct"],
                    result[kind, b, "standard", "Fixed"],
                ]
            )
            if geom != "standard" and (kind, b, "standard", policy) in result:
                _, reference, flagged = result[kind, b, "standard", policy]
                refs.append(("Standard PATCH", reference, flagged))
            if shooting_horizon is not None and shooting_horizon != b:
                _, reference, flagged = result[kind, shooting_horizon, "standard", "Shooting"]
                refs.append((f"Shooting B={shooting_horizon}", reference, flagged))
        if policy == "Matched PATCH":
            refs.append(result[kind, b, geom, "Matched shooting"])
        if policy == "Paired lift":
            refs.append(result[kind, b, geom, "Paired direct"])
        key = {"seed": seed, "kind": kind, "B": b, "geometry": geom}
        for other in refs:
            _compare(tables["paired"], key, policy, scores, fallback, other)


def _summary(rows, seeds, contrast=False):
    """Equal weight per fit. Keep controls once and flag every empty-pool fallback."""
    from scipy.stats import t

    fields = ["kind", "B", "geometry", "policy", "split"] + (["comparator"] if contrast else [])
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
        for field in ("final_success", "success"):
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


def _text(config, summary, deltas):
    def show(value, fmt=".2f"):
        return "—" if value is None else format(value, fmt)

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
            label = NAMES.get(row["policy"], row["policy"])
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
            ci = (
                "—"
                if row["fits"] < 2
                else f"[{row['delta_final_success_lo']:+.2f}, {row['delta_final_success_hi']:+.2f}]"
            )
            pool = "shared" if row["policy"] == "Matched PATCH" else "all"
            shot = config["shooting_horizon"] if independent else row["B"]
            out.append(
                f"| {row['kind']} | {row['B']} | {shot} | {row['geometry']} | {pool} | "
                f"{show(row['delta_final_success_pp'], '+.2f')} | {ci} | {row['fits']}/{len(config['seeds'])} |"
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
    out = root / task["id"]
    cfg = pushing.settings(config)
    stages = {s["name"]: s["tasks"] for s in pushing.graph(config)}
    tables = {"teachers": [], "seeds": [], "paired": []}
    for seed in config["seeds"]:
        _one_seed(root, cfg, stages, seed, tables, config.get("shooting_horizon"))
    tables["summary"] = list(_summary(tables["seeds"], config["seeds"]))
    tables["deltas"] = list(_summary(tables["paired"], config["seeds"], True))
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    write_text(out / "report.md", _text(config, tables["summary"], tables["deltas"]))
    group = f"peano-{config['study']}-{config['run_id'][:12]}"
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
                    if "comparator" in r:
                        code += "-vs-" + r["comparator"]
                    logger.metrics(code, r)
        for r in tables["teachers"]:
            if r["condition"] == "pooled":
                # Pooled across proposal types within a fit, still one record per seed.
                code = f"teacher/{r['kind']}/b{r['B']}/{r['geometry']}/{r['pool']}/s{r['seed']}"
                logger.metrics(code, r)
