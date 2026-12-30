"""Saved-result reductions. All comparisons retain within-episode pairing."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

EVENTS = ("equality", "tolerance", "full")
MEASURES = (
    "handoff_error",
    "handoff_benefit",
    "end_error",
    "end_benefit",
    "refined_miss",
    "model_miss",
    "slack",
    "peak",
    "command_change",
    "delta",
    "occupancy",
    "base_occupancy",
    "hold",
    "seconds",
    "derivative_calls",
    "model_calls",
    "min_slack",
    "endpoint_error",
    "repairs",
)


def groups(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def union(values):
    status = set(values)
    if "witness" in status:
        return "witness"
    if status == {"excluded"}:
        return "excluded"
    return "unresolved"


def classify(row, reach, direction, path):
    if row["recovered"]:
        return "verified"
    if row["model_valid"]:
        return "audit_missing" if row["valid"] is None else "audit_failed"
    if row["solver_reason"] == "reference_unavailable":
        return "no_reference"
    if reach.get("full") == "excluded":
        return "physically_excluded"
    if path.get("final") == "witness" and path.get("intermediate") == "excluded":
        return "prescribed_path_obstruction" if not row["gravity_offset"] else "physical_path_only"
    if (
        row["method"] in ("fixed", "lift", "constrained", "constrained_half")
        and direction.get("feasible") is False
    ):
        return "local_tangent_incompatible"
    if not row["solver_ok"]:
        if row["gravity_offset"]:
            return "model_solver_failure"
        if reach.get("equality") == "witness":
            return "solver_failure_with_fixed_witness"
        if reach.get("full") == "witness":
            return "solver_failure_with_tolerance_witness"
        return "solver_failure"
    return row["reason"]


def collapse(rows):
    """Retrospective union and the predeclared model-only deployment rule."""
    seq = sorted(rows, key=lambda r: r["horizon"])
    if len(set(r["horizon"] for r in seq)) != len(seq):
        raise ValueError("Repeated horizon within a start")
    first = next((r for r in seq if r["model_valid"]), None)
    yes = any(r["recovered"] for r in seq)
    known = all(r["useful"] is not None for r in seq)
    out = {
        k: seq[0][k]
        for k in ("cell", "method", "start", "episode_id", "anchor", "radius", "eligible")
    }
    out.update(
        model_valid=first is not None,
        recovered=yes,
        useful=any(r["useful"] for r in seq) if known else None,
        any_restart=any(r["any_restart"] for r in seq),
        deployed=first["horizon"] if first else None,
        deploy_valid=bool(first and first["recovered"]),
        deploy_gain=(first.get("delta") if first else 0) if known else None,
        verified_gain=(first.get("delta") if first and first["recovered"] else 0)
        if known
        else None,
        horizons=[r["horizon"] for r in seq],
    )
    for event in EVENTS:
        out[event] = union(r[event] for r in seq)
        out["combined_" + event] = union(r["combined_" + event] for r in seq)
    return out


def summary(rr):
    n = len(rr)
    ok = sum(r["recovered"] for r in rr)
    known = [r for r in rr if r["full"] == "witness"]
    valid = sum(r["model_valid"] for r in rr)
    utility = [r for r in rr if r["useful"] is not None]
    out = dict(
        attempts=n,
        model_valid=valid,
        recovered=ok,
        rate=ok / n,
        any_restart=sum(r["any_restart"] for r in rr),
        utility_n=len(utility),
        useful=sum(r["useful"] for r in utility) if len(utility) == n else None,
        witness_n=len(known),
        recovered_on_witness=sum(r["recovered"] for r in known),
        missed_witnesses=sum(not r["recovered"] for r in known),
    )
    out["useful_rate"] = out["useful"] / n if out["useful"] is not None else None
    for event in EVENTS:
        for prefix in ("", "combined_"):
            k = prefix + event
            counts = Counter(r[k] for r in rr)
            out.update(
                {
                    k + "_" + s: counts[s]
                    for s in ("witness", "excluded", "unresolved", "unsupported")
                }
            )
            out[k + "_lower"] = counts["witness"] / n
            out[k + "_upper"] = 1 - counts["excluded"] / n
    if "deployed" in rr[0]:
        out["deploy_verified"] = sum(r["deploy_valid"] for r in rr)
        values = ("deploy_gain", "verified_gain")
    else:
        out.update(
            solver_ok=sum(r["solver_ok"] for r in rr),
            unavailable=sum(r["solver_reason"] == "reference_unavailable" for r in rr),
            missing_replay=sum(r["valid"] is None and r["model_valid"] for r in rr),
        )
        values = (*MEASURES, "raw_gain", "verified_gain")
    for k in values:
        vals = [r[k] for r in rr if r.get(k) is not None]
        out[k + "_n"] = len(vals)
        out[k + "_mean"] = float(np.mean(vals)) if vals else None
    return out


def by(rows, *keys):
    for key, rr in groups(rows, *keys).items():
        yield {**dict(zip(keys, key, strict=True)), **summary(rr)}


def partition(rows):
    """Distinct units, never pool single starts with start–horizon pairs."""
    for key, rr in groups(rows, "horizon").items():
        yield str(key[0]), rr
    yield "joint", rows
    for name in ("any", "multi"):
        ss = [r for r in rows if name == "any" or r["horizon"] > 1]
        if ss:
            yield name, [collapse(v) for v in groups(ss, "start").values()]


@lru_cache(maxsize=32)
def draws(n):
    return np.random.default_rng([3321, 713, n]).integers(n, size=(2000, n))


def contrast(pairs):
    """Episode cluster bootstrap of ratio of counts, including zero-change episodes."""
    counts = defaultdict(lambda: [0, 0])
    for left, right in pairs:
        if (left["start"], left["episode_id"]) != (right["start"], right["episode_id"]):
            raise ValueError("Unpaired source")
        v = counts[left["episode_id"]]
        v[0] += int(right["recovered"]) - int(left["recovered"])
        v[1] += 1
    ids = sorted(counts)
    dif, n = np.asarray([counts[k] for k in ids]).T
    out = dict(
        episodes=len(n),
        by_episode_pp={str(k): 100 * d / b for k, d, b in zip(ids, dif, n, strict=True)},
        difference_pp=100 * dif.sum() / n.sum(),
        lo_pp=None,
        hi_pp=None,
        loo_min_pp=None,
        loo_max_pp=None,
    )
    if len(n) > 1:
        j = draws(len(n))
        stats = 100 * dif[j].sum(1) / n[j].sum(1)
        lo, hi = np.quantile(stats, [0.025, 0.975])
        loo = 100 * (dif.sum() - dif) / (n.sum() - n)
        out.update(
            lo_pp=lo,
            hi_pp=hi,
            loo_min_pp=min(loo),
            loo_max_pp=max(loo),
            leave_one_out_pp=dict(zip(map(str, ids), loo, strict=True)),
        )
    return out


def transition(pairs):
    counts = Counter((a["recovered"], b["recovered"]) for a, b in pairs)
    gains = [(a, b) for a, b in pairs if b["recovered"] and not a["recovered"]]
    result = dict(
        n=len(pairs),
        both=counts[True, True],
        old_only=counts[True, False],
        new_only=counts[False, True],
        neither=counts[False, False],
        **contrast(pairs),
    )
    for k in ("full", "equality", "combined_full", "combined_equality"):
        already = sum(a[k] == "witness" for a, b in gains)
        new = sum(a[k] == "excluded" and b[k] == "witness" for a, b in gains)
        result.update(
            {k + "_already": already, k + "_new": new, k + "_uncertain": len(gains) - already - new}
        )
    if all(r["useful"] is not None for pair in pairs for r in pair):
        result["useful_difference_pp"] = (
            100 * sum(int(b["useful"]) - int(a["useful"]) for a, b in pairs) / len(pairs)
        )
    return result


def compare(rows):
    """Intersection is by start AND horizon before aggregating starts."""
    tables = groups(rows, "cell", "method")
    contrasts = []
    for name in {k[0] for k in tables}:
        for a, b in (
            ("lift", "direct"),
            ("lift", "fixed"),
            ("lift", "shooting"),
            ("lift", "unchanged"),
            ("lift", "shared"),
            ("lift", "constrained"),
            ("lift", "combined"),
            ("direct", "constrained"),
            ("direct", "shared_direct"),
            ("shared_direct", "shared"),
            ("shared", "combined"),
            ("constrained", "combined"),
            ("constrained", "constrained_half"),
        ):
            contrasts.append(((name, a), (name, b)))
        if "-" in name:
            for a in ("lift", "shared", "direct", "constrained"):
                contrasts.append(((name.split("-")[0], a), (name, a)))
                if "-replay-" in name:
                    contrasts.append(((name.replace("-replay-", "-recorded-"), a), (name, a)))
    for a, b in (
        ("d3c3s3", "d3c4s3"),
        ("d3c3s3", "d2.5c3s3"),
        ("d3c4s3", "d2.5c4s3"),
        ("d2.5c2.5s3", "d2.5c3s3"),
        ("d2.5c3s3", "d2.5c4s3"),
        ("d3c3s3", "d3c3s4"),
        ("d3c4s3", "d3c4s4"),
        ("d3c3s4", "d3c4s4"),
    ):
        for method in {k[1] for k in tables}:
            contrasts.append(((a, method), (b, method)))
    for left, right in sorted(contrasts):
        if left not in tables or right not in tables:
            continue

        def indexed(rr):
            return {(r["start"], r["horizon"]): r for r in rr}

        l, r = indexed(tables[left]), indexed(tables[right])
        match = sorted(l.keys() & r.keys())
        if not match:
            continue
        for scope in ("all", "common_eligible"):
            if scope == "common_eligible" and left[0].split("c")[0] == right[0].split("c")[0]:
                continue
            keys = [k for k in match if scope == "all" or l[k]["eligible"] and r[k]["eligible"]]
            if not keys:
                continue
            for (unit, x), (other, y) in zip(
                partition([l[k] for k in keys]), partition([r[k] for k in keys]), strict=True
            ):
                if unit != other:
                    raise ValueError("Different outcome units")
                pairs = list(zip(x, y, strict=True))
                meta = dict(
                    left=left[0],
                    right=right[0],
                    old=left[1],
                    new=right[1],
                    scope=scope,
                    unit=unit,
                    left_unmatched=len(l) - len(match),
                    right_unmatched=len(r) - len(match),
                )
                yield dict(**meta, **transition(pairs))
                if scope == "all":
                    for event in ("full", "equality"):
                        # At start level, retain a union over all common horizons
                        # before restricting to independently witnessed cases.
                        known = [(u, v) for u, v in pairs if u[event] == v[event] == "witness"]
                        if known:
                            yield {**meta, "scope": "known_" + event, **transition(known)}


def diagnostic_counts(windows, directions, tau):
    by_window = groups(windows, "cell", "horizon")
    for (cell,), ww in groups((w for w in windows if w["horizon"] > 1), "cell").items():
        by_window[cell, "multi"] = ww
    for (cell, h), ww in by_window.items():
        active = [w for w in ww if w["active"]]
        rows = (
            directions.get((cell, h), [])
            if h != "multi"
            else [r for (c, b), group in directions.items() if c == cell and b > 1 for r in group]
        )
        for scope, ss in [("all", rows), ("active", [r for r in rows if r["active"]])]:
            stats = dict(
                cell=cell,
                horizon=h,
                scope=scope,
                windows=len(ww),
                active_windows=len(active),
                saturated_windows=sum(r["saturated"] > 0 for r in ww),
                saturated_commands=sum(r["saturated"] for r in ww),
                commands=sum(w["horizon"] for w in ww),
                inward=sum(r.get("inward") is True for r in active),
                inward_unknown=sum(r.get("inward") is None for r in active),
                fits_half_tau=sum((r.get("rho_lin") or 0) >= 0.5 * tau for r in active),
                attempts=len(ss),
                no_tangent=sum(r.get("feasible") is False for r in ss),
                unknown_tangent=sum(r.get("feasible") is None for r in ss),
                no_tangent_tight=sum(r.get("feasible_tight") is False for r in ss),
            )
            for k in (
                "blocked",
                "blocked_fixed",
                "blocked_9",
                "blocked_99",
                "blocked_999",
                "blocked_tight",
            ):
                stats[k] = sum(r.get(k) is True for r in ss)
                stats[k + "_n"] = sum(r.get(k) is not None for r in ss)
            yield stats
