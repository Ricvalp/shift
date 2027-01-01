"""Verified, equally weighted fit summaries for frozen-policy comparisons."""

import csv
import math
import statistics
from itertools import product
from pathlib import Path

from rechunk.artifacts import receipt
from rechunk.io import write_csv, write_text

from . import design
from .metrics import METRICS

_EVENTS = ("success", "final_success")
_DELTAS = tuple(f"delta_{field}" for field in METRICS)
_COUNTS = tuple(f"{name}_{event}" for event in _EVENTS for name in ("wins", "losses"))


def _read(path, fit, k, counts, *, comparisons=False):
    expected = [(p,) for p in design.POLICIES]
    if comparisons:
        expected = [(a, b, k) for a, b in design.PAIRS]
        if k != 4:
            expected.extend((p, p, 4) for p in design.POLICIES)
    remaining = {(c, s, *key) for c, s, key in product(design.CELLS, design.SPLITS, expected)}
    table = {}
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["cell"], r["type"])
            key += (r["left"], r["right"], int(r["right_k"])) if comparisons else (r["policy"],)
            if key not in remaining or int(r["seed"]) != fit or int(r["k"]) != k:
                raise ValueError(f"Unexpected or duplicate group {key} in {path}")
            remaining.remove(key)
            n = counts[r["type"]]
            row = {f: float(r[f]) for f in (_DELTAS if comparisons else METRICS)}
            if int(r["trials"]) != n or n <= 0 or not all(map(math.isfinite, row.values())):
                raise ValueError(f"Invalid trials or scores for {key} in {path}")
            if comparisons:
                row.update({f: int(r[f]) for f in _COUNTS})
            elif min(row.values()) < 0 or not row["final_success"] <= row["success"] <= 1:
                raise ValueError(f"Invalid rate or distance for {key} in {path}")
            table[key] = row
    if remaining:
        raise ValueError(f"Missing {len(remaining)} groups in {path}")
    return table


def _seed(root, plan, fit, k, counts):
    path = root / f"k{k}/seed-{fit}"
    ident, _, parents = design.identity(plan, fit, k)
    done = receipt(path, ident)
    required = {"policies.csv", "comparisons.csv", "motion.html", "tracking.json"}
    if done["parents"] != parents or not required <= done["files"].keys():
        raise ValueError(f"Missing outputs or wrong parents in {path}")
    scores = _read(path / "policies.csv", fit, k, counts)
    pairs = _read(path / "comparisons.csv", fit, k, counts, comparisons=True)
    baseline = scores if k == 4 else _seed(root, plan, fit, 4, counts)[0]
    for (cell, split, left, right, right_k), row in pairs.items():
        a = scores[cell, split, left]
        b = (scores if right_k == k else baseline)[cell, split, right]
        n = counts[split]
        for f in METRICS:
            if not math.isclose(row[f"delta_{f}"], a[f] - b[f], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Inconsistent paired difference for {f} in {path}")
        for f in _EVENTS:
            wins, losses = row[f"wins_{f}"], row[f"losses_{f}"]
            both = n * a[f] - wins
            if (
                not math.isclose(both, round(both), abs_tol=1e-9)
                or not math.isclose(both, n * b[f] - losses, abs_tol=1e-9)
                or min(wins, losses, round(both), n - wins - losses - round(both)) < 0
            ):
                raise ValueError(f"Inconsistent paired counts for {f} in {path}")
    return scores, pairs


def _aggregate(tables, seeds, k, counts, *, comparisons=False):
    keys = ("cell", "type") + (("left", "right", "right_k") if comparisons else ("policy",))
    result = {}
    for key in tables[0]:
        row = dict(zip(keys, key, strict=True))
        row.update(k=k, seeds=seeds, n=len(seeds), trials_per_seed=counts[row["type"]])
        for field in _DELTAS if comparisons else METRICS:
            values = [t[key][field] for t in tables]
            row[f"mean_{field}"] = statistics.fmean(values)
            row[f"sd_{field}"] = statistics.stdev(values) if len(values) > 1 else None
        if comparisons:
            row.update({f: sum(t[key][f] for t in tables) for f in _COUNTS})
        result[key] = row
    return result


def _delta(row, event):
    mean, sd = row[f"mean_delta_{event}"], row[f"sd_delta_{event}"]
    return f"{100 * mean:+.2f}" + (f" ± {100 * sd:.2f}" if sd is not None else "")


def _report(k, seeds, n, scores, pairs):
    def name(policy):
        return design.DISPLAY.get(policy, policy)

    lines = [
        f"# Planar pushing · Execute {k} actions per policy call",
        "",
        (
            f"Frozen policies, one demonstration and goal, {n:,} controlled trials per fit. "
            "Training prefixes remain four actions long. Only the execution interval varies."
        ),
        (
            "Success requires the T to be within 2 cm and 0.15 rad in the same frame. "
            "Tracking uses the expert at the same time. Pose columns average steps 1 through "
            "the end of each trial. Smaller errors are better."
        ),
        "",
        (
            "Differences are left minus right in percentage points, mean ± sample SD across fits. "
            "A single fit has no SD. Matched policies use the shared training examples for that pair."
        ),
        "",
        "[All splits and metrics](summary.csv) · [Paired differences](paired.csv) · "
        + " · ".join(f"[Motion {s}](../seed-{s}/motion.html)" for s in seeds),
    ]
    for cell in design.CELLS:
        lines += [
            "",
            f"## {cell.capitalize()} dynamics",
            "",
            "| Policy | Any % | Final % | State @4 | State @8 | T position (mm) | Angle (rad) |"
            + (" Δ any vs K=4 | Δ final vs K=4 |" if k != 4 else ""),
            "|---|" + "---:|" * (8 if k != 4 else 6),
        ]
        for policy in design.POLICIES:
            r = scores[cell, "controlled", policy]
            line = (
                f"| {name(policy)} | {100 * r['mean_success']:.2f}"
                f" | {100 * r['mean_final_success']:.2f}"
                f" | {r['mean_state_error_4']:.5f} | {r['mean_state_error_8']:.5f}"
                f" | {1000 * r['mean_position_error_m_mean']:.3f}"
                f" | {r['mean_rotation_error_rad_mean']:.5f} |"
            )
            if k != 4:
                pair = pairs[cell, "controlled", policy, policy, 4]
                line += f" {_delta(pair, 'success')} | {_delta(pair, 'final_success')} |"
            lines.append(line)
        lines += ["", "| Left | Right | Δ any | Δ final |", "|---|---|---:|---:|"]
        for a, b in design.PAIRS:
            r = pairs[cell, "controlled", a, b, k]
            lines.append(
                f"| {name(a)} | {name(b)} | {_delta(r, 'success')} | {_delta(r, 'final_success')} |"
            )
    return "\n".join(lines) + "\n"


def collect(root: Path, plan: dict, k: int) -> None:
    """Rebuild only derived tables once the whole seed barrier has passed."""
    seeds, cfg = plan["seeds"], plan["source_cfg"]
    if not seeds or len(set(seeds)) != len(seeds) or k not in plan["horizons"]:
        raise ValueError("Invalid seed set or horizon")
    n = len(cfg["phases"]) * cfg["repeats"]
    counts = {"controlled": n * len(cfg["offsets"]) ** 2, "natural": n, "nominal": cfg["repeats"]}
    data = [_seed(root, plan, fit, k, counts) for fit in seeds]
    scores = _aggregate([s for s, _ in data], seeds, k, counts)
    pairs = _aggregate([p for _, p in data], seeds, k, counts, comparisons=True)
    text = _report(k, seeds, counts["controlled"], scores, pairs)
    dest = root / f"k{k}/report"
    write_csv(dest / "summary.csv", scores.values())
    write_csv(dest / "paired.csv", pairs.values())
    write_text(dest / "report.md", text)
