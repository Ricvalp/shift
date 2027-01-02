"""Paired autonomous outcomes for frozen pushing designs on new policy fits."""

from functools import cache
from math import sqrt
from statistics import stdev
from typing import NamedTuple

import numpy as np
from scipy.stats import t

from . import paths_selection
from .pushing_bounds import COPIES, EQUAL, MATCHED
from .pushing_paths import METHODS

GRIDS = ("heldout", "development")
CONTROLS = {"continued": "Continued BC", "base": "Base"}
SHARED = ("shared_constrained", "shared_shooting")
BALANCED = {"equal_" + method: name for method, name in EQUAL.items()}
POLICIES = {
    **METHODS,
    **dict(zip(SHARED, MATCHED["constrained"], strict=True)),
    **BALANCED,
    **COPIES,
    **CONTROLS,
}
ORDER = ("constrained", "shooting", "lift", "direct")
COMPARISONS = (
    ("constrained", "shooting"),
    ("constrained", "direct"),
    ("constrained", "lift"),
    ("lift", "shooting"),
    ("lift", "direct"),
    ("direct", "shooting"),
)
POSE = ("final_success", "success")
PASSAGE = ("safe_final_success", *POSE, "collision", "crossed")


class Cell(NamedTuple):
    H: int
    B: int
    pulse_mm: int | None
    method: str


def _design(winners):
    """Make every contrast from the development lock, without inspecting any scores."""
    if winners.keys() != METHODS.keys():
        raise ValueError("Expected one frozen design per correction method")
    selected = {m: Cell(winners[m]["H"], winners[m]["B"], winners[m]["pulse_mm"], m) for m in ORDER}
    pairs = [("tuned", selected[m], selected[other]) for m, other in COMPARISONS]
    cells = []
    for design in dict.fromkeys(c[:3] for c in selected.values()):
        group = {m: Cell(*design, m) for m in (*ORDER, *SHARED, *BALANCED, *COPIES)}
        cells.extend(group.values())
        pairs.extend(("same", group[m], group[other]) for m, other in COMPARISONS)
        pairs.append(("shared", group[SHARED[0]], group[SHARED[1]]))
        pairs.extend(("targets", group["constrained"], group[m]) for m in COPIES)
        for m in ("equal_constrained", "equal_lift"):
            pairs.append(("equal", group[m], group["equal_shooting"]))
        for cell in group.values():
            for control in CONTROLS:
                pairs.append(("control", cell, Cell(cell.H, 0, None, control)))
    for h in sorted({c.H for c in cells}):
        cells.extend(Cell(h, 0, None, m) for m in CONTROLS)
    return selected, cells, pairs


def _events(scores, fields, trials):
    """Keep the original order of the already verified handoffs and inference draws."""
    events = {}
    for field in fields:
        x = np.asarray(scores[field])
        if (
            not trials
            or x.shape != (trials,)
            or x.dtype.kind not in "biuf"
            or not np.isin(x, (0, 1)).all()
        ):
            raise ValueError(f"Expected {trials} paired binary observations for {field}")
        events[field] = x.astype(bool, copy=False)
    if np.any(events["final_success"] & ~events["success"]):
        raise ValueError("Final pose success requires an any-frame hit")
    if "safe_final_success" in events:
        safe = events["final_success"] & ~events["collision"] & events["crossed"]
        if not np.array_equal(safe, events["safe_final_success"]):
            raise ValueError("Inconsistent safe final success")
    return events


def _paired(left, right):
    """Take a signed difference of counts before dividing, even for unsigned inputs."""
    result = {}
    for field, a in left.items():
        b = right[field]
        wins = int(np.count_nonzero(a > b))
        losses = int(np.count_nonzero(a < b))
        result[f"wins_{field}"] = wins
        result[f"losses_{field}"] = losses
        result[f"delta_{field}"] = (wins - losses) / len(a)
    return result


@cache
def _multiplier(n):
    return float(t.ppf(0.975, n - 1)) / sqrt(n)


def _summary(rows, fields, paired):
    """Keep all fit seeds. A BC substitution invalidates the entire treatment estimate."""
    n = len(rows)
    trials = rows[0]["trials"]
    fallback = [r["seed"] for r in rows if r["fallback"]]
    stats = dict(
        fits=n,
        trials_per_fit=trials,
        fallbacks=len(fallback),
        fallback_seeds=fallback,
        available=not fallback,
    )
    for field in fields:
        # Integer counts give exact signs and exact ties even for cancelling deltas.
        if paired:
            name, unit = "delta_" + field, "_pp"
            counts = [r["wins_" + field] - r["losses_" + field] for r in rows]
        else:
            name, unit = field, "_pct"
            counts = [r["count_" + field] for r in rows]
        avg = 100 * sum(counts) / (n * trials)
        stats["operational_" + name + unit] = avg
        stats[name + unit] = None if fallback else avg
        if paired:
            width = None
            if n > 1 and not fallback:
                width = _multiplier(n) * 100 * stdev(counts) / trials
            stats[name + "_lo"] = None if width is None else avg - width
            stats[name + "_hi"] = None if width is None else avg + width
            stats[name + "_positive"] = None if fallback else sum(d > 0 for d in counts)
            stats[name + "_ties"] = None if fallback else counts.count(0)
            stats[name + "_negative"] = None if fallback else sum(d < 0 for d in counts)
    return stats


def _rates(events):
    row = {}
    for field, a in events.items():
        hits = int(np.count_nonzero(a))
        row["count_" + field] = hits
        row[field] = hits / len(a)
    return row


def _check_pools(grid_fits, cells, seeds):
    """The same post-training fit must serve every split and grid."""
    for seed in seeds:
        counts = {}
        for cell in cells:
            cohorts = {
                (values["labels"], fallback)
                for scores, fallback in (fits[cell, seed] for fits in grid_fits.values())
                for values in scores.values()
            }
            if len(cohorts) != 1:
                raise ValueError(
                    f"Different labels or fallback status across evaluations for {cell}"
                )
            ((labels, fallback),) = cohorts
            if (
                type(labels) is not int
                or not 0 <= labels <= (paths_selection.MAX_LABELS if cell.B else 0)
                or fallback is not (bool(cell.B) and not labels)
            ):
                raise ValueError("Inconsistent fallback or label count")
            counts[cell] = labels
        for settings in {c[:3] for c in cells if c.B}:
            n = {m: counts[Cell(*settings, m)] for m in (*METHODS, *SHARED, *BALANCED, *COPIES)}
            if any(n[m] != n["constrained"] for m in COPIES):
                raise ValueError("Copied targets need the full constrained support")
            if n[SHARED[0]] != n[SHARED[1]] or n[SHARED[0]] > min(n["constrained"], n["shooting"]):
                raise ValueError("Inconsistent sizes for shared training pools")
            if {n[m] for m in BALANCED} != {min(n[m] for m in EQUAL)}:
                raise ValueError("Inconsistent sizes for equal training pools")


def analyze(config, results):
    """Reduce verified traces keyed by (grid, seed, H, B, pulse_mm, method).

    The caller checks handoff identities and ordering before extracting scores.
    Each grid has separate splits. Fresh zero disturbances and naturally reached
    states never enter the primary outcome.
    """
    lock, seeds = config["selection"], config["seeds"]
    selected, cells, pairs = _design(lock["winners"])
    fields = PASSAGE if lock["metric"] == "safe_final_success" else POSE
    if (
        lock["metric"] != paths_selection.metric(lock["outcome"])
        or not seeds
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Invalid outcome or fit seeds")
    expected = {(grid, s, *cell) for grid in GRIDS for s in seeds for cell in cells}
    if results.keys() != expected:
        raise ValueError("Missing or unexpected grid, fit seed or frozen policy")
    tables = dict(seeds=[], summary=[], paired=[], deltas=[])
    grid_fits = {
        grid: {(c, s): results[grid, s, *c] for c in cells for s in seeds} for grid in GRIDS
    }
    for grid, fits in grid_fits.items():
        splits = fits[cells[0], seeds[0]][0]
        if "controlled" not in splits or any(sc.keys() != splits.keys() for sc, _ in fits.values()):
            raise ValueError(f"Unpaired evaluation splits on {grid}")
    _check_pools(grid_fits, cells, seeds)
    for grid, fits in grid_fits.items():
        splits = fits[cells[0], seeds[0]][0]
        for split, first in splits.items():
            trials = np.asarray(first["success"]).size
            events = {}
            for c in cells:
                key = dict(
                    grid=grid,
                    split=split,
                    **c._asdict(),
                    policy=POLICIES[c.method],
                    selected=c == selected.get(c.method),
                )
                rows = []
                for s in seeds:
                    scores, fallback = fits[c, s]
                    values = scores[split]
                    events[c, s] = _events(values, fields, trials)
                    rows.append(
                        dict(
                            **key,
                            seed=s,
                            trials=trials,
                            fallback=fallback,
                            labels=values["labels"],
                            **_rates(events[c, s]),
                        )
                    )
                tables["seeds"].extend(rows)
                tables["summary"].append(dict(**key, **_summary(rows, fields, False)))

            for comparison, a, b in pairs:
                if a.H != b.H and split == "natural":
                    continue  # Different bases generate different natural handoffs.
                key = dict(
                    grid=grid,
                    split=split,
                    comparison=comparison,
                    primary=(
                        grid == "heldout"
                        and split == "controlled"
                        and comparison == "tuned"
                        and a.method == "constrained"
                        and b.method == "shooting"
                    ),
                    **a._asdict(),
                    policy=POLICIES[a.method],
                    comparator=POLICIES[b.method],
                    **{"comparator_" + k: v for k, v in b._asdict().items()},
                )
                rows = [
                    dict(
                        **key,
                        seed=s,
                        trials=trials,
                        fallback=fits[a, s][1] or fits[b, s][1],
                        **_paired(events[a, s], events[b, s]),
                    )
                    for s in seeds
                ]
                tables["paired"].extend(rows)
                tables["deltas"].append(dict(**key, **_summary(rows, fields, True)))
    return tables


def _show(value, fmt=".2f"):
    return "—" if value is None else format(value, fmt)


def _label(row, prefix=""):
    name = row["comparator"] if prefix else row["policy"]
    h, b, radius = (row[prefix + k] for k in ("H", "B", "pulse_mm"))
    return f"{name} ({h}/{b}/{radius})" if b else f"{name} (H={h})"


def _interval(row, key):
    if row[key + "_lo"] is None:
        return "—"
    return f"[{row[key + '_lo']:+.2f}, {row[key + '_hi']:+.2f}]"


def _by_fit(tables, metric):
    """Display every fit in the primary comparison, including failed augmentation."""
    rows = [r for r in tables["paired"] if r["primary"]]
    counts = {
        (r["seed"], r["method"]): "BC" if r["fallback"] else r["count_" + metric]
        for r in tables["seeds"]
        if r["grid"] == "heldout" and r["split"] == "controlled" and r["selected"]
    }
    lines = [
        "## Primary comparison on held-out offsets",
        "",
        f"{_label(rows[0])} minus {_label(rows[0], 'comparator_')}. "
        f"Successful trials out of {rows[0]['trials']:,} per fit.",
        "",
        "| Fit | Constrained PATCH | CCIL-MS | Difference (pp) |",
        "|---:|---:|---:|---:|",
    ]
    for r in rows:
        s = r["seed"]
        delta = "—" if r["fallback"] else f"{100 * r['delta_' + metric]:+.2f}"
        lines.append(f"| {s} | {counts[s, 'constrained']} | {counts[s, 'shooting']} | {delta} |")
    [primary] = [r for r in tables["deltas"] if r["primary"]]
    key = "delta_" + metric
    lines.append("")
    if primary["available"]:
        lines.append(
            f"The mean difference was **{primary[key + '_pp']:+.2f} percentage points** "
            f"with 95% interval {_interval(primary, key)}."
        )
    else:
        lines.append(
            "The primary comparison is unavailable because at least one fit used continued BC."
        )
    return lines


def _controlled(tables, grid, lock):
    metric = lock["metric"]
    passage = metric == "safe_final_success"
    target = "delta_" + metric
    title = "Held-out offsets" if grid == "heldout" else "Original offsets · secondary"
    lines = [
        "",
        f"## {title}",
        "",
        "| Policy (H / B / radius) | Selected | "
        + ("Safe final % | Collision % | Crossed % | " if passage else "")
        + "Final pose % | Any pose % | BC fallbacks |",
        "|---|---|" + "---:|" * (6 if passage else 3),
    ]
    for row in tables["summary"]:
        if row["grid"] != grid or row["split"] != "controlled":
            continue
        extra = ""
        if passage:
            extra = "".join(
                f"{_show(row[k + '_pct'])} | "
                for k in ("safe_final_success", "collision", "crossed")
            )
        lines.append(
            f"| {_label(row)} | {'yes' if row['selected'] else '—'} | {extra}"
            f"{_show(row['final_success_pct'])} | {_show(row['success_pct'])} | {row['fallbacks']} |"
        )
    lines.extend(
        [
            "",
            "### Paired differences in percentage points",
            "",
            "| Comparison | Policy | Comparator | "
            + ("Safe final | " if passage else "")
            + "Final pose | Any pose | 95% interval | Fits +/0/− | BC fallbacks |",
            "|---|---|---|" + ("---:|" if passage else "") + "---:|---:|---|---|---:|",
        ]
    )
    settings = {
        tuple(lock["winners"][m][k] for k in ("H", "B", "pulse_mm"))
        for m in ("lift", "constrained")
    }
    for row in tables["deltas"]:
        if row["grid"] != grid or row["split"] != "controlled":
            continue
        comparison, method = row["comparison"], row["method"]
        design = tuple(row[k] for k in ("H", "B", "pulse_mm"))
        if comparison == "control":
            if method not in METHODS or design != tuple(
                lock["winners"][method][k] for k in ("H", "B", "pulse_mm")
            ):
                continue
        elif comparison != "tuned" and design not in settings:
            continue
        signs = "—"
        if row["available"]:
            signs = "/".join(str(row[target + "_" + k]) for k in ("positive", "ties", "negative"))
        diff = "".join(
            f"{_show(row['delta_' + k + '_pp'], '+.2f')} | "
            for k in (("safe_final_success", *POSE) if passage else POSE)
        )
        lines.append(
            f"| {comparison} | {_label(row)} | {_label(row, 'comparator_')} | "
            f"{diff}{_interval(row, target)} | {signs} | {row['fallbacks']} |"
        )
    return lines


def text(config, tables):
    lock = config["selection"]
    metric = lock["metric"]
    passage = metric == "safe_final_success"
    lines = [
        f"# Planar pushing · {lock['outcome']} · exact dynamics",
        "",
        "One demonstration, four actions per replan. Policy settings give prediction length H, "
        "correction length B and assisted training radius in mm/s. Each method's selected setting "
        "was fixed on the development grid before fitting the new policies.",
        "",
        "The primary outcome is "
        + (
            "safe final success. The T must finish beyond the gate "
            "in the goal pose, with no tool or object collision including the inherited prefix. "
            "Ordinary pose scores ignore the gate."
            if passage
            else "final pose success."
        )
        + " Pose success requires position within 2 cm and orientation within 0.15 rad "
        "simultaneously. Any pose counts a hit at any frame including the handoff. "
        "Controlled trials weight approach, contact and rotation equally.",
        "",
        "Differences are policy minus comparator. The intervals and positive/zero/negative "
        "fit counts refer to the primary outcome. Descriptive 95% Student t intervals use "
        "paired fit differences conditional on this demonstration. When H changes, controlled "
        "starts and seeds align but base policies, clean windows, learner proposals and "
        "sampling noise can differ.",
        "",
        "A continued BC substitution for any empty label pool makes the affected estimate "
        "unavailable. The operational CSV columns keep the outcomes of every fit including "
        "substitutions.",
        "",
        *_by_fit(tables, metric),
        "",
        "Tuned compares each method at its own setting. Same uses common settings with "
        "all accepted labels. Shared uses the intersection of accepted IDs. Equal uses "
        "the smallest accepted pool size across both PATCH variants and CCIL-MS. "
        "The target controls use the constrained teacher's accepted IDs with demonstrated "
        "commands at clean or disturbed states. Controls use the same H. "
        "Overlapping comparisons reuse the same policies and trials.",
    ]
    for grid in GRIDS:
        lines.extend(_controlled(tables, grid, lock))
    lines.extend(
        [
            "",
            "[All rates](summary.csv) · [All differences](deltas.csv) · "
            "[By fit](seeds.csv) · [Paired by fit](paired.csv)",
            "",
            "The CSVs include separate splits and every frozen setting. Per-fit rates and "
            "differences are fractions. Natural handoffs are paired only within H.",
            "",
        ]
    )
    return "\n".join(lines)
