"""Pair exact pushing teacher audits within a single fit and pulse radius."""

from itertools import combinations
from math import isclose
from statistics import fmean

METHODS = ("constrained", "lift", "shooting")
COSTS = ("solver_seconds", "model_calls", "derivative_calls")
BENEFITS = (
    "handoff_benefit",
    "end_benefit",
    "handoff_translation_benefit_m",
    "end_translation_benefit_m",
    "handoff_rotation_benefit_rad",
    "end_rotation_benefit_rad",
)


def _bounded(row):
    """Only constrained PATCH can restart with bounded continuation."""
    if row["method"] != "constrained":
        return False
    value = row.get("bounded_attempted")
    if type(value) is bool:
        return value
    if value not in ("True", "False"):
        raise ValueError(f"Invalid bounded restart flag for proposal {row['id']}")
    return value == "True"


def _validate(teachers):
    """A restart on a bound must preserve every ordinary PATCH success."""
    lift = teachers["lift"]
    if not lift or any(rows.keys() != lift.keys() for rows in teachers.values()):
        raise ValueError("Unpaired teacher proposals")
    for i, original in lift.items():
        for method, rows in teachers.items():
            row = rows[i]
            if (
                row["method"] != method
                or int(row["id"]) != i
                or row["condition"] != original["condition"]
                or row["condition"] not in ("natural", "assisted")
                or row["time"] != original["time"]
                or not row["reason"]
                or row["accepted"] != (row["reason"] == "ok")
                or any(row[k] < 0 for k in COSTS)
            ):
                raise ValueError(f"Invalid {method} audit for proposal {i}")
        candidate = teachers["constrained"][i]
        retried = _bounded(candidate)
        if retried != (original["reason"] == "bounds"):
            raise ValueError(f"Missing or unexpected bounded restart for proposal {i}")
        if not retried and original["reason"] != candidate["reason"]:
            raise ValueError(f"Smooth PATCH decision changed for proposal {i}")
        if original["accepted"] and any(
            not isclose(original[k], candidate[k], rel_tol=1e-9, abs_tol=1e-10) for k in BENEFITS
        ):
            raise ValueError(f"Smooth PATCH outcome changed for proposal {i}")


def _coverage(key, rows):
    accepted = [r for r in rows if r["accepted"]]
    # A bounded restart can end in the interior. Count the scalar components
    # on a face in the returned label separately from restart attempts.
    active = None
    if key["method"] == "constrained":
        active = [int(r["active_bounds"]) for r in accepted]
        if any(not 0 <= n <= key.get("B", 16) * 2 for n in active):
            raise ValueError("Invalid active component count")
    return {
        **key,
        "attempted": len(rows),
        "accepted": len(accepted),
        "acceptance": len(accepted) / len(rows),
        "bounded_attempted": sum(map(_bounded, rows)),
        "bounded_accepted": sum(map(_bounded, accepted)),
        "accepted_with_active_bounds": sum(n > 0 for n in active) if active is not None else None,
        "mean_active_bounds": fmean(active) if active else None,
        **{f"mean_{k}": fmean(r[k] for r in rows) for k in COSTS},
        **{f"mean_{k}": fmean(r[k] for r in accepted) if accepted else None for k in BENEFITS},
    }


def _overlap(key, a, b):
    shared = [i for i in a if a[i]["accepted"] and b[i]["accepted"]]
    gained = sum(r["accepted"] and not b[i]["accepted"] for i, r in a.items())
    lost = sum(r["accepted"] and not a[i]["accepted"] for i, r in b.items())
    row = {
        **key,
        "attempted": len(a),
        "shared": len(shared),
        "gained": gained,
        "lost": lost,
        "neither": len(a) - len(shared) - gained - lost,
    }
    for k in BENEFITS:
        row[f"method_{k}"] = fmean(a[i][k] for i in shared) if shared else None
        row[f"comparator_{k}"] = fmean(b[i][k] for i in shared) if shared else None
        row[f"delta_{k}"] = fmean(a[i][k] - b[i][k] for i in shared) if shared else None
    return row


def summarize(seed, pulse_mm, audits, *, horizon=None):
    """Use all attempts for costs and coverage, shared acceptances for paired gains."""
    # Preserve the three-teacher B=16 study's original export schema.
    b = 16 if horizon is None else horizon
    methods = METHODS if horizon is None else (*METHODS, "direct")
    if set(audits) != {("exact", b, "standard", m) for m in methods}:
        raise ValueError(f"Expected exact B={b} teachers {methods}")
    teachers = {m: audits["exact", b, "standard", m] for m in methods}
    _validate(teachers)
    tables = {"coverage": [], "overlap": [], "rejections": []}
    for condition in ("natural", "assisted", "pooled"):
        key = {"seed": seed, "pulse_mm": pulse_mm, "condition": condition}
        if horizon is not None:
            key["B"] = b
        group = {}
        for method, by_id in teachers.items():
            group[method] = {
                i: r
                for i, r in by_id.items()
                if condition == "pooled" or r["condition"] == condition
            }
            rows = list(group[method].values())
            if not rows:
                raise ValueError(f"Missing {condition} proposals")
            label = {**key, "method": method}
            tables["coverage"].append(_coverage(label, rows))
            for reason in sorted({r["reason"] for r in rows if not r["accepted"]}):
                rejected = [r for r in rows if r["reason"] == reason]
                tables["rejections"].append(
                    {
                        **label,
                        "reason": reason,
                        "rejected": len(rejected),
                        "bounded_rejected": sum(map(_bounded, rejected)),
                    }
                )
        for method, comparator in combinations(methods, 2):
            pair = {**key, "method": method, "comparator": comparator}
            tables["overlap"].append(_overlap(pair, group[method], group[comparator]))
    return tables
