"""Reconcile paired constrained PATCH retries and account for solver work."""

from collections import Counter, defaultdict
from math import fsum, isfinite
from numbers import Integral, Real

from rechunk.io import write_csv, write_text

CAPS = (128, 512, 2048)
COSTS = ("seconds", "model_calls", "derivative_calls")


def _counts(row, fields):
    for field in fields:
        x = row[field]
        if isinstance(x, bool) or not isinstance(x, Integral) or x < 0:
            raise ValueError(f"Invalid {field} count")


def _check_costs(row):
    _counts(row, ("seed", "pulse_mm", "model_calls", "derivative_calls"))
    if (
        not isinstance(row["seconds"], Real)
        or isinstance(row["seconds"], bool)
        or row["seconds"] < 0
    ):
        raise ValueError("Invalid solver time")
    if any(isinstance(v, Real) and not isfinite(v) for v in row.values()):
        raise ValueError("Nonfinite retry data")


def _check_case(attempts):
    """The higher budget can only change a solve stopped at the previous cap."""
    if set(attempts) != set(CAPS):
        raise ValueError("Expected one decision at every cap for each selected case")
    prev = None
    for cap in CAPS:
        row = attempts[cap]
        reason, s, error = row["reason"], row["s"], row["endpoint_error"]
        if (
            type(row["accepted"]) is not bool
            or type(row["executed"]) is not bool
            or not isinstance(reason, str)
            or not reason
            or row["accepted"] != (reason == "ok")
            or row["steps"] > cap
            or (
                s is not None
                and (not isinstance(s, Real) or isinstance(s, bool) or not 0 <= s <= 1)
            )
            or (
                error is not None
                and (not isinstance(error, Real) or isinstance(error, bool) or error < 0)
            )
            or (row["accepted"] and (error is None or s not in (None, 1)))
            or (reason == "step_limit" and (row["steps"] != cap or s == 1))
        ):
            raise ValueError(f"Invalid retry decision at cap {cap}")
        if prev is None:
            if row["executed"] or reason != "step_limit":
                raise ValueError("Expected an archived step-limit rejection")
        else:
            repeat = prev["reason"] == "step_limit"
            if row["time"] != prev["time"] or row["executed"] != repeat:
                raise ValueError("Unpaired source time or incorrect retry eligibility")
            if repeat:
                if row["steps"] < prev["steps"]:
                    raise ValueError("Retry stopped before the previous step limit")
            elif any(row[k] != prev[k] for k in ("reason", "steps", "s", "endpoint_error", *COSTS)):
                raise ValueError("A carried decision or its cost changed")
        prev = row


def _sum(rows, field):
    values = (r[field] for r in rows)
    return fsum(values) if field == "seconds" else sum(values)


def _summaries(key, originals, selected):
    """Replace original solve costs for a fixed cap. Charge only actual reruns to the study."""
    attempted = sum(r["attempted"] for r in originals)
    original_ok = sum(r["accepted"] for r in originals)
    archived = selected[CAPS[0]]
    unchanged_rejections = attempted - original_ok - len(archived)
    if unchanged_rejections < 0:
        raise ValueError("More retries than baseline rejections")
    unchanged_cost = {}
    for field in COSTS:
        original = _sum(originals, field)
        residual = original - _sum(archived, field)
        # Baseline elapsed seconds can be a rounded sum over the original solves.
        slack = 1e-12 * max(1, original) if field == "seconds" else 0
        if residual < -slack:
            raise ValueError(f"Selected {field} exceed baseline total")
        unchanged_cost[field] = max(residual, 0)
    cumulative = Counter()
    for cap in CAPS:
        cases = selected[cap]
        executed = [r for r in cases if r["executed"]]
        recovered = sum(r["accepted"] for r in cases)
        limited = sum(r["reason"] == "step_limit" for r in cases)
        row = {
            **key,
            "cap": cap,
            "fits": len(originals),
            "attempted": attempted,
            "accepted": original_ok + recovered,
            "coverage_pct": 100 * (original_ok + recovered) / attempted,
            "gain_pp": 100 * recovered / attempted,
            "selected": len(cases),
            "executed": len(executed),
            "new_recoveries": sum(r["accepted"] for r in executed),
            "recovered": recovered,
            "step_limit": limited,
            "other_selected_failures": len(cases) - recovered - limited,
            "unchanged_rejections": unchanged_rejections,
        }
        for field in COSTS:
            extra = _sum(executed, field)
            cumulative[field] += extra
            row[f"retry_{field}"] = extra
            row[f"cumulative_retry_{field}"] = cumulative[field]
            row[f"fixed_{field}"] = unchanged_cost[field] + _sum(cases, field)
        yield row


def summarize(rows, baseline):
    by_fit = {}
    for group in baseline:
        _check_costs(group)
        _counts(group, ("attempted", "accepted"))
        key = group["pulse_mm"], group["seed"]
        if key in by_fit or not group["attempted"] or group["accepted"] > group["attempted"]:
            raise ValueError("Invalid or duplicate baseline group")
        by_fit[key] = group
    radii = sorted({r for r, _ in by_fit})
    seeds = sorted({s for _, s in by_fit})
    if not by_fit or len(by_fit) != len(radii) * len(seeds):
        raise ValueError("Missing paired baseline fits")

    cases = defaultdict(dict)
    selected = defaultdict(list)
    reasons = Counter()
    for row in rows:
        _check_costs(row)
        _counts(row, ("id", "time", "cap", "steps"))
        key = row["pulse_mm"], row["seed"]
        attempts = cases[key, row["id"]]
        if key not in by_fit or row["cap"] in attempts:
            raise ValueError("Unexpected or duplicate retry")
        attempts[row["cap"]] = row
        selected[*key, row["cap"]].append(row)
    for attempts in cases.values():
        _check_case(attempts)
        for row in attempts.values():
            if not row["accepted"]:
                reasons[row["pulse_mm"], row["seed"], row["cap"], row["reason"]] += 1

    per_seed, summary = [], []
    for radius in radii:
        totals = defaultdict(list)
        for seed in seeds:
            original = by_fit[radius, seed]
            group = {c: selected[radius, seed, c] for c in CAPS}
            per_seed.extend(_summaries({"pulse_mm": radius, "seed": seed}, [original], group))
            for cap in CAPS:
                totals[cap].extend(group[cap])
        summary.extend(_summaries({"pulse_mm": radius}, [by_fit[radius, s] for s in seeds], totals))
    return {
        "summary": summary,
        "seeds": per_seed,
        "attempts": [cases[k][c] for k in sorted(cases) for c in CAPS],
        "rejections": [
            {"pulse_mm": r, "seed": s, "cap": c, "reason": reason, "count": n}
            for (r, s, c, reason), n in sorted(reasons.items())
        ],
    }


def _text(summary):
    spent = fsum(r["retry_seconds"] for r in summary)
    lines = [
        "# Constrained PATCH · Integration budget",
        "",
        (
            "Only the bounded continuation step limit changes. Each row covers the entire "
            "proposal bank at one radius across fits. Natural prefixes recur across radii. "
            "A recovery is a newly accepted training label. Policy success is untested here."
        ),
        "",
        (
            "| mm/s | Cap | Accepted / attempted | Coverage | Gain (pp) | New / run | "
            "At limit | Other selected failures |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        new = f"{r['new_recoveries']} / {r['executed']}" if r["executed"] else "—"
        lines.append(
            f"| {r['pulse_mm']} | {r['cap']} | {r['accepted']} / {r['attempted']} | "
            f"{r['coverage_pct']:.2f}% | {r['gain_pp']:+.2f} | {new} | {r['step_limit']} | "
            f"{r['other_selected_failures']} |"
        )
    lines.extend(
        [
            "",
            (
                "Gain is relative to the original 128-step coverage. New / run counts new "
                "labels among solves executed at this stage. Only cases still at the "
                "limit advance. Earlier successes and other terminal decisions carry forward."
            ),
            "",
            "## Solver work",
            "",
            (
                f"Additional retry work totaled {spent:.2f} summed solver seconds. Parallel "
                "workers can overlap. Fixed-cap estimates replace each selected case’s "
                "original cost with its effective cost at the indicated cap, counting each "
                "proposal once. Costs include both smooth and bounded work. Model and "
                "derivative calls are in single-step equivalents."
            ),
            "",
            (
                "| mm/s | Cap | Retry seconds | Cumulative retry seconds | Fixed-cap seconds | "
                "Fixed-cap model calls | Fixed-cap derivative calls |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summary:
        lines.append(
            f"| {r['pulse_mm']} | {r['cap']} | {r['retry_seconds']:.2f} | "
            f"{r['cumulative_retry_seconds']:.2f} | {r['fixed_seconds']:.2f} | "
            f"{r['fixed_model_calls']} | {r['fixed_derivative_calls']} |"
        )
    lines.extend(
        [
            "",
            (
                "[Summary](summary.csv) · [By fit](seeds.csv) · [Selected cases](attempts.csv) · "
                "[Selected rejection reasons](rejections.csv)"
            ),
            "",
            "[Representative retries](motion.html)",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(out, rows, baseline, logger):
    tables = summarize(rows, baseline)
    for name, records in tables.items():
        write_csv(out / f"{name}.csv", records)
    write_text(out / "report.md", _text(tables["summary"]))
    for r in tables["summary"]:
        logger.metrics(f"budget/r{r['pulse_mm']:03d}/cap{r['cap']}", r)
