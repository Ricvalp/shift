"""Pair saved Panda solver outcomes with the fixed-finger diagnostic by proposal ID."""

from collections import Counter
from math import isfinite
from statistics import mean

import numpy as np

from rechunk.io import write_csv, write_text

from .study_protocol import POOLS, TRAIN

NAMES = {
    "lift": "PATCH",
    "constrained": "Constrained PATCH",
    "direct": "Direct",
    "shooting": "CCIL-MS",
}
ERRORS = ("state_4", "state_8", "cube_mm_4", "cube_mm_8")
CONDITIONS = ("original", "fixed")


def _index(rows):
    by_id = {r["id"]: r for r in rows}
    if not by_id or len(by_id) != len(rows):
        raise ValueError("Empty or duplicate Panda proposal IDs")
    return by_id


def _decisions(original, fixed):
    left, right = _index(original), _index(fixed)
    if left.keys() != right.keys():
        raise ValueError("Mismatched Panda proposal IDs")
    for key in sorted(left):
        a, b = left[key], right[key]
        identity = {k: a[k] for k in ("id", "phase", "kind", "t", "q")}
        if any(b[k] != value for k, value in identity.items()) or a["phase"] not in TRAIN:
            raise ValueError(f"Changed proposal identity for {key}")
        if any(r["results"].keys() != NAMES.keys() for r in (a, b)):
            raise ValueError(f"Incomplete teacher comparison for {key}")
        arm_a, arm_b = (np.asarray(r["prefix"]) for r in (a, b))
        if (
            arm_a.shape != (4, 8)
            or arm_b.shape != arm_a.shape
            or not np.array_equal(arm_a[:, :7], arm_b[:, :7])
        ):
            raise ValueError(f"Changed arm commands for {key}")
        fit = int(key.split("-", 1)[0].removeprefix("s"))
        for method in NAMES:
            for condition, source in zip(CONDITIONS, (a, b), strict=True):
                result = source["results"][method]
                d, native, ok = result["diagnostics"], result["native"], result["ok"]
                if (
                    ok != (native is not None)
                    or ok != (result["reason"] == "ok")
                    or (ok and not d["eligible"])
                ):
                    raise ValueError(f"Inconsistent label status for {condition} {key} {method}")
                first = d.get("first_rejected_step") or {}
                row = dict(
                    **identity,
                    fit=fit,
                    method=method,
                    condition=condition,
                    accepted=ok,
                    reason=result["reason"],
                    eligible=d["eligible"],
                    rank=d.get("rank"),
                    first_rejection_s=first.get("s"),
                    first_rejection_end=first.get("end"),
                    first_rejection_reason=first.get("reason"),
                    initial_error=d.get("initial_error"),
                    endpoint_error=d.get("endpoint_error"),
                    bounded_attempted=d["bounded_attempted"],
                    model_calls=d["model_calls"],
                    derivative_calls=d["derivative_calls"],
                    seconds=d["seconds"],
                    incremental_seconds=d["incremental_seconds"],
                )
                for metric in ERRORS:
                    baseline = source["unchanged"][metric]
                    corrected = native[metric] if ok else None
                    if not isfinite(baseline) or (ok and not isfinite(corrected)):
                        raise ValueError(f"Nonfinite {metric} for {condition} {key} {method}")
                    row[f"unchanged_{metric}"] = baseline
                    row[f"corrected_{metric}"] = corrected
                    row[f"gain_{metric}"] = baseline - corrected if ok else None
                yield row


def _transfer(rows, common):
    accepted = [r for r in rows if r["accepted"]]
    shared = [r for r in accepted if r["id"] in common]
    reasons = Counter(r["reason"] for r in rows if not r["accepted"])
    stats = dict(
        attempts=len(rows),
        eligible=sum(r["eligible"] for r in rows),
        accepted=len(accepted),
        no_labels=not accepted,
        no_drift=reasons["no_drift"],
        rejections=dict(sorted(reasons.items())),
        common=len(shared),
        bounded_attempts=sum(r["bounded_attempted"] for r in rows),
    )
    for k in ("model_calls", "derivative_calls", "seconds", "incremental_seconds"):
        stats[f"mean_{k}"] = mean(r[k] for r in rows)
    for k in ERRORS:
        for label in ("unchanged", "corrected", "gain"):
            name = f"{label}_{k}"
            stats[name] = mean(r[name] for r in accepted) if accepted else None
        stats[f"common_gain_{k}"] = mean(r[f"gain_{k}"] for r in shared) if shared else None
    return stats


def _summaries(rows):
    for phase in ("all", *TRAIN):
        for method in NAMES:
            group = [r for r in rows if r["method"] == method and phase in ("all", r["phase"])]
            if not group:
                continue
            sides = [[r for r in group if r["condition"] == c] for c in CONDITIONS]
            old, new = ({r["id"] for r in side if r["accepted"]} for side in sides)
            n = len(sides[0])
            comparison = dict(
                phase=phase,
                method=method,
                attempts=n,
                original=len(old),
                fixed=len(new),
                original_rate=len(old) / n,
                fixed_rate=len(new) / n,
                difference_pp=100 * (len(new) - len(old)) / n,
                gained=len(new - old),
                lost=len(old - new),
                common=len(old & new),
                neither=n - len(old | new),
            )
            transfers = [
                dict(phase=phase, method=method, condition=condition, **_transfer(side, old & new))
                for condition, side in zip(CONDITIONS, sides, strict=True)
            ]
            yield comparison, transfers


def _pools(rows):
    # Both policies in a matched comparison use this same intersection.
    for fit in sorted({r["fit"] for r in rows}):
        fixed = [r for r in rows if r["fit"] == fit and r["condition"] == "fixed"]
        accepted = {
            m: {r["id"] for r in fixed if r["method"] == m and r["accepted"]} for m in NAMES
        }
        for name in (*NAMES, "shared_lift", "paired_constrained"):
            methods = POOLS[name]
            ids = set.intersection(*(accepted[m] for m in methods))
            yield dict(
                fit=fit,
                pool=name,
                methods=list(methods),
                labels=len(ids),
                empty=not ids,
                ids=sorted(ids),
            )


def _report(comparisons, transfers, pools, fixture, initial):
    lines = [
        "# PandaPickCube · Fixed gripper diagnostic",
        "",
        "The original experiment uses the stored gripper commands during the prefix "
        "and optimizes all eight correction channels. The fixed condition replays the expert "
        "gripper schedule through both the prefix and correction and optimizes the seven arm "
        "channels. Paired IDs preserve the proposed arm commands. Changing the gripper schedule "
        "can change the handoff itself.",
        "",
        "## Accepted labels",
        "",
        "Gained IDs were accepted only with the fixed schedule. Lost IDs were accepted only "
        "in the original experiment. The final column counts IDs accepted in both conditions. "
        "Every proposal remains in the denominator, including cases already within tolerance "
        "(`no_drift`). These are teacher outcomes. Student policy success remains unmeasured.",
        "",
        "| Phase | Teacher | Original | Fixed | Change (pp) | Gained | Lost | Both |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    if fixture:
        lines[2:2] = ["**Software check only. Includes a synthetic proposal.**", ""]
    for r in comparisons:
        n = r["attempts"]
        lines.append(
            f"| {r['phase']} | {NAMES[r['method']]} | {r['original']}/{n} | {r['fixed']}/{n} | "
            f"{r['difference_pp']:+.2f} | {r['gained']} | {r['lost']} | {r['common']} |"
        )
    lines.extend(
        [
            "",
            "## Available labels with the fixed schedule",
            "",
            "An empty pool cannot support its intended training comparison. "
            "Matched pools require both teachers to accept the same ID.",
            "",
            "| Seed | Teacher or matched pair | Labels |",
            "|---:|---|---:|",
        ]
    )
    for r in pools:
        label = " and ".join(NAMES[m] for m in r["methods"])
        count = "0 (empty)" if r["empty"] else r["labels"]
        lines.append(f"| {r['fit']} | {label} | {count} |")
    lines.extend(
        [
            "",
            "## Native recovery on each teacher’s accepted IDs",
            "",
            "Gain is mean error with unchanged expert commands minus mean error with corrected "
            "commands from the same disturbed state in native MuJoCo. Positive values mean closer "
            "tracking. State error includes scaled pose, velocity and actuator targets. It excludes "
            "solver history. Cube error measures center distance in mm. Step 4 is the first replan "
            "and step 8 is the correction endpoint. No label was selected using these gains.",
            "",
            "Accepted populations can differ. The dash marks an empty sample. "
            "[Transfer data](transfer.csv) also gives gains restricted to each teacher’s IDs "
            "accepted in both conditions.",
            "",
            "| Phase | Teacher | Condition | Labels | State 4 | State 8 | Cube 4 | Cube 8 |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in transfers:
        gains = [f"{r[f'gain_{k}']:+.4g}" if r["accepted"] else "—" for k in ERRORS]
        lines.append(
            f"| {r['phase']} | {NAMES[r['method']]} | {r['condition']} | {r['accepted']} | "
            + " | ".join(gains)
            + " |"
        )
    if initial:
        lines.extend(
            [
                "",
                "## Initial PATCH tangent",
                "",
                "Each probe uses the demonstrated trajectory at s = 0 and the direction toward "
                "one proposed prefix. It includes every ID, even those requiring no correction. "
                "Incompatibility means that the scaled linear residual exceeds the solver tolerance. "
                "Unstable rank stops the solve before that test.",
                "",
                "| Phase | Condition | Solved | Incompatible | Unstable rank | Other failures |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for r in initial:
            other = r["total"] - r["solved"] - r["incompatible"] - r["unstable_rank"]
            lines.append(
                f"| {r['phase']} | {r['variant']} | {r['solved']}/{r['total']} | "
                f"{r['incompatible']} | {r['unstable_rank']} | {other} |"
            )
    lines.extend(
        [
            "",
            "## Rejections and solver work",
            "",
            "Costs average over all attempts, including failures. Constrained PATCH pays the "
            "standalone cost of the smooth solve even when it reuses that result. "
            "Compilation and node differences can affect timings. "
            "[Per-ID decisions](decisions.csv) include incremental seconds.",
            "",
            "See the [initial residuals](initial.csv) and [singular spectra](initial.json) "
            "for the local equation at the start of transport. Later steps can still fail "
            "after a compatible initial tangent.",
            "",
            "| Phase | Teacher | Condition | Model calls | Derivative calls | Seconds | Rejections |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for r in transfers:
        failures = ", ".join(f"{reason} ({n})" for reason, n in r["rejections"].items())
        lines.append(
            f"| {r['phase']} | {NAMES[r['method']]} | {r['condition']} | "
            f"{r['mean_model_calls']:.1f} | {r['mean_derivative_calls']:.1f} | "
            f"{r['mean_seconds']:.3g} | {failures or '—'} |"
        )
    return "\n".join(lines) + "\n"


def compare(original, fixed, out, log, *, initial=()):
    """Report a paired teacher diagnostic using only recorded decisions and native errors."""
    rows = list(_decisions(original, fixed))
    comparisons, transfers = [], []
    for comparison, sides in _summaries(rows):
        comparisons.append(comparison)
        transfers.extend(sides)
    pools = list(_pools(rows))
    write_csv(out / "decisions.csv", rows)
    write_csv(out / "comparison.csv", comparisons)
    write_csv(out / "transfer.csv", transfers)
    write_csv(out / "pools.csv", pools)
    fixture = any(r["kind"] == "fixture" for r in rows)
    write_text(out / "report.md", _report(comparisons, transfers, pools, fixture, initial))
    for r in comparisons:
        log.metrics(f"comparison/{r['phase']}/{r['method']}", r)
    for r in transfers:
        log.metrics(f"transfer/{r['condition']}/{r['phase']}/{r['method']}", r)
    for r in pools:
        log.metrics(f"pools/s{r['fit']}/{r['pool']}", r)
