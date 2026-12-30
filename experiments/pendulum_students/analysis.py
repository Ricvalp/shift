"""Saved-result reductions for the pendulum diagnostics and autonomous students."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from rechunk.io import seed

DRAWS = 2000
KEY = ("H", "K", "B", "count", "updates", "pool", "arm")


def spec(t):
    return {k: t[k] for k in KEY}


def name(t):
    if t["arm"] == "historical":
        return "historical"
    h = t["H"]
    if t["pool"] == "diagnostic":
        return f"n{t['count']}-u{t['updates']}"
    return f"h{h}-k{t['K']}-b{t['B']}-{t['pool']}-{t['arm']}"


def check_outcomes(task, bank, evaluation, outcomes):
    cases = bank["cases"]
    if (
        evaluation["bank_id"] != bank["bank_id"]
        or evaluation["n"] != len(cases)
        or any(evaluation[k] != task[k] for k in ("H", "K"))
    ):
        raise ValueError(f"Different evaluation design in {task['name']}")
    for i, (ref, r) in enumerate(zip(cases, outcomes, strict=True)):
        if (
            ref["case"] != i
            or any(r[k] != v for k, v in ref.items())
            or any(r[k] != task[k] for k in ("H", "K"))
        ):
            raise ValueError(f"Unpaired outcome {task['name']}, case {i}")
        k, steps = r["K"], r["steps"]
        if (
            type(r["hold"]) is not bool
            or not 0 <= r["upright_steps"] <= steps
            or r["occupancy"] != r["upright_steps"] / steps
            or r["queries"] != (steps + k - 1) // k
            or r["hold"] != (r["capture_s"] is not None)
            or r["first_censored"] != (r["first_upright_s"] is None)
            or r["capture_censored"] != (r["capture_s"] is None)
            or r["first_censored"] != (r["upright_steps"] == 0)
        ):
            raise ValueError(f"Inconsistent outcomes in {task['name']}, case {i}")


def groups(rows, fit_ids):
    scopes = defaultdict(list)
    for r in rows:
        role = r["role"]
        if role == "train":
            role = "train" if r["demo_id"] in fit_ids else "unused"
        scopes[role].append(r)
        if role == "perturbed":
            scopes[f"radius-{r['radius']:g}"].append(r)
            scopes[f"time-{r['time']}"].append(r)
            scopes[f"phase-{r['phase']}"].append(r)
    return scopes


def describe(rows):
    out = {"cases": len(rows), "episodes": len({r["episode"] for r in rows})}
    for k in (
        "occupancy",
        "hold",
        "expert_occupancy",
        "expert_hold",
        "saturation",
        "clipped",
        "peak_speed",
        "queries",
    ):
        out[k] = float(np.mean([r[k] for r in rows]))
    for k in ("first_upright", "capture"):
        times = [r[k + "_s"] for r in rows if r[k + "_s"] is not None]
        out[k + "_events"] = len(times)
        out[k + "_conditional_s"] = float(np.mean(times)) if times else None
        # A miss consumes all the remaining time. No imputed time after the deadline.
        out[k + "_penalized_s"] = float(
            np.mean([r["duration_s"] if r[k + "_s"] is None else r[k + "_s"] for r in rows])
        )
    return out


def episode_means(rows):
    """Deduct each reset's own unperturbed anchor before pooling the four radii."""
    nominal = {}
    clean = {}
    perturbed = defaultdict(list)
    for r in rows:
        e = r["episode"]
        if r["role"] == "anchor":
            if (e, r["time"]) in nominal:
                raise ValueError("Repeated zero-offset control")
            nominal[e, r["time"]] = r
        elif r["role"] == "clean":
            if e in clean:
                raise ValueError("Duplicate reset")
            clean[e] = r
        elif r["role"] == "perturbed":
            perturbed[e].append(r)
    if not clean or set(clean) != set(perturbed):
        raise ValueError("Missing perturbed or clean episode")
    for e in sorted(clean):
        trials = perturbed[e]
        refs = [nominal[e, r["time"]] for r in trials]
        values = {"episode": e, "perturbations": len(trials)}
        for k in ("occupancy", "hold"):
            values["clean_" + k] = float(clean[e][k])
            values["perturbed_" + k] = float(np.mean([r[k] for r in trials]))
            values["anchor_" + k] = float(np.mean([r[k] for r in refs]))
            values["change_" + k] = values["perturbed_" + k] - values["anchor_" + k]
        yield values


def summarize(by_seed, expected):
    grouped = defaultdict(list)
    for r in by_seed:
        grouped[r["policy"], r["scope"]].append(r)
    for (policy, scope), rows in sorted(grouped.items()):
        seeds = sorted(r["seed"] for r in rows)
        ref = rows[0]
        if len(set(seeds)) != len(seeds) or any(
            spec(r) != spec(ref) or r["cases"] != ref["cases"] or r["episodes"] != ref["episodes"]
            for r in rows
        ):
            raise ValueError(f"Duplicate or misaligned seed in {policy}")
        full = 1 if ref["arm"] == "historical" else len(expected)
        result = dict(
            **spec(ref),
            policy=policy,
            scope=scope,
            seeds=seeds,
            fits=len(rows),
            planned_fits=full,
            complete=len(rows) == full,
            cases_per_fit=ref["cases"],
            episodes=ref["episodes"],
            fallbacks=sum(r["fallback"] for r in rows),
        )
        for k in (
            "occupancy",
            "hold",
            "saturation",
            "clipped",
            "expert_occupancy",
            "expert_hold",
            "queries",
            "peak_speed",
            "capture_penalized_s",
            "first_upright_penalized_s",
        ):
            values = [r[k] for r in rows]
            result[k] = float(np.mean(values))
            if k in ("occupancy", "hold"):
                result[k + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        for k in ("first_upright", "capture"):
            denom = sum(r[k + "_events"] for r in rows)
            result[k + "_events"] = denom
            total = sum((r[k + "_conditional_s"] or 0) * r[k + "_events"] for r in rows)
            result[k + "_conditional_s"] = total / denom if denom else None
        yield result


@lru_cache(maxsize=12)
def _weights(axis, n):
    rng = np.random.default_rng(seed("pendulum-student-bootstrap-v1", axis, n))
    return rng.multinomial(n, np.full(n, 1 / n), size=DRAWS) / n


def paired_stats(diff):
    """Paired differences, crossed resampling of seed and whole reset episode.

    Rows are fits, columns are independently drawn reset episodes. No method is
    resampled separately. Every episode carries all of its times and offsets.
    """
    if diff.ndim != 2 or min(diff.shape) == 0 or not np.isfinite(diff).all():
        raise ValueError("Expected finite, rectangular, paired differences")
    nf, ne = diff.shape
    point = 100 * diff.mean()
    interval = (None, None)
    if nf > 1 and ne > 1:
        draws = np.sum((_weights("seed", nf) @ diff) * _weights("episode", ne), axis=1)
        interval = tuple(float(x) for x in 100 * np.quantile(draws, [0.025, 0.975]))
    per_seed = diff.mean(axis=1) * 100
    return {
        "delta_pp": float(point),
        "lo_pp": interval[0],
        "hi_pp": interval[1],
        "positive_fits": int((per_seed > 0).sum()),
        "per_seed_pp": per_seed.tolist(),
    }


def comparisons(by_episode):
    """Within a policy family compare to identical parents and exposure.

    Additional comparisons hold either the fitted chunk or the correction block fixed.
    """
    series = defaultdict(dict)
    meta = {}
    for t in by_episode:
        key = t["policy"]
        identity = t["seed"], t["episode"]
        if identity in series[key]:
            raise ValueError("Repeated policy/fit/episode contrast")
        series[key][identity] = t
        meta[key] = spec(t)
    for right in sorted(series):
        t = meta[right]
        if t["pool"] == "diagnostic" or t["arm"] == "historical":
            continue
        choices = {}
        if t["arm"] != "base":
            choices["base"] = name(dict(t, pool="control", arm="base", B=0))
        if t["B"]:
            choices["continued"] = name(dict(t, pool="control", arm="continued", B=0))
            if t["arm"] == "constrained":
                for m in ("duplicate", "copied", "shooting", "direct", "lift"):
                    choices[m] = name(dict(t, arm=m))
        if t["K"] > 1:
            choices["same_fit_K1"] = name(dict(t, K=1))
        if t["H"] > 1:
            choices["single_action"] = name(dict(t, H=1, K=1))
        for kind, left in choices.items():
            if left not in series:
                continue
            l, r = series[left], series[right]
            common = sorted(l.keys() & r.keys())
            if not common:
                continue
            seeds = sorted({s for s, e in common})
            episodes = sorted({e for s, e in common})
            if len(common) != len(seeds) * len(episodes):
                raise ValueError("Unbalanced paired reset bank")
            for scope in ("clean", "perturbed", "change"):
                for outcome in ("occupancy", "hold"):
                    key = scope + "_" + outcome
                    matrix = np.array(
                        [[r[s, e][key] - l[s, e][key] for e in episodes] for s in seeds]
                    )
                    yield dict(
                        left=left,
                        right=right,
                        contrast=kind,
                        scope=scope,
                        metric=outcome,
                        seeds=seeds,
                        episodes=len(episodes),
                        left_unmatched=len(l) - len(common),
                        right_unmatched=len(r) - len(common),
                        fallback=any(l[k]["fallback"] or r[k]["fallback"] for k in common),
                        **paired_stats(matrix),
                    )
