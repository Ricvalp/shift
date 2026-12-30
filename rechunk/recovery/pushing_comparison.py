"""Pair PATCH and shooting within one dynamics condition and training seed."""

import numpy as np


POLICY_PAIRS = {
    "all": ("ReCHUNK", "Shooting"),
    "matched": ("Matched PATCH", "Matched shooting"),
}


def shared_ids(labels, b):
    """Match the two teachers before drawing post-training minibatches."""
    patch, shooting = labels["lift"], labels["shooting"]
    ids = sorted(patch.keys() & shooting.keys())
    for i in ids:
        a, c = patch[i], shooting[i]
        if (
            a["id"] != i
            or c["id"] != i
            or a["condition"] != c["condition"]
            or a["time"] != c["time"]
            or not np.array_equal(a["query"], c["query"])
            or not np.array_equal(a["actions"][b:], c["actions"][b:])
        ):
            raise ValueError(f"Inconsistent paired training example {i}")
    return ids


def _index(rows, fields):
    by_key = {}
    for r in rows:
        key = tuple(r[k] for k in fields)
        if key in by_key:
            raise ValueError(f"Duplicate observation {key}")
        by_key[key] = r
    return by_key


def _paired(rows, field, names, keys, metadata):
    a, b = [_index((r for r in rows if r[field] == name), keys) for name in names]
    if not a or a.keys() != b.keys():
        raise ValueError(f"Missing paired observations for {names}")
    for k in sorted(a):
        if any(a[k].get(f) != b[k].get(f) for f in metadata):
            raise ValueError(f"Mismatched observations {k} for {names}")
        yield a[k], b[k]


def _mean(rows, field):
    return float(np.mean([r[field] for r in rows])) if rows else None


def teacher_comparison(audits):
    """Keep unconditional acceptance and work separate from conditional quality."""
    pairs = list(_paired(audits, "method", ("lift", "shooting"), ("id",), ("condition", "time")))
    for condition in ("pooled", *sorted({a["condition"] for a, _ in pairs})):
        group = [(a, b) for a, b in pairs if condition == "pooled" or a["condition"] == condition]
        shared = [(a, b) for a, b in group if a["accepted"] and b["accepted"]]
        for pool in POLICY_PAIRS:
            row = dict(condition=condition, pool=pool, proposals=len(group), shared=len(shared))
            for j, name in enumerate(("patch", "shooting")):
                attempts = [p[j] for p in group]
                chosen = [
                    p[j] for p in (shared if pool == "matched" else group) if p[j]["accepted"]
                ]
                if pool == "all":
                    row[name + "_acceptance"] = _mean(attempts, "accepted")
                    for metric in ("solver_seconds", "model_calls", "derivative_calls"):
                        row[name + "_" + metric] = _mean(attempts, metric)
                row[name + "_labels"] = len(chosen)
                for metric in (
                    "handoff_benefit",
                    "end_benefit",
                    "improved_at_k",
                    "helped",
                    "handoff_translation_benefit_m",
                    "end_translation_benefit_m",
                    "handoff_rotation_benefit_rad",
                    "end_rotation_benefit_rad",
                ):
                    row[name + "_" + metric] = _mean(chosen, metric)
            row["available"] = bool(row["patch_labels"] and row["shooting_labels"])
            for metric in ("handoff_benefit", "end_benefit"):
                row["delta_" + metric] = (
                    row["patch_" + metric] - row["shooting_" + metric] if row["available"] else None
                )
            yield row


def policy_comparison(results):
    """Same handoffs and deployment draws, positive differences favor PATCH."""
    for pool, names in POLICY_PAIRS.items():
        pairs = list(
            _paired(
                results,
                "policy",
                names,
                ("group", "row"),
                ("type", "phase", "draw", "dx", "dy", "handoff_step"),
            )
        )
        counts = set()
        for a, b in pairs:
            if any(r["fallback"] != (r["distinct_labels"] == 0) for r in (a, b)):
                raise ValueError("Inconsistent fallback flag")
            counts.add((a["distinct_labels"], b["distinct_labels"]))
        if len(counts) != 1:
            raise ValueError("Inconsistent training counts across trials")
        n, m = counts.pop()
        if pool == "matched" and n != m:
            raise ValueError("Different counts for matched student cohorts")
        for split in ("controlled", "natural", "nominal"):
            trials = [(a, b) for a, b in pairs if a["type"] == split]
            if not trials:
                raise ValueError(f"Missing evaluation split {split}")
            row = dict(
                pool=pool,
                type=split,
                trials=len(trials),
                patch_labels=n,
                shooting_labels=m,
                available=bool(n and m),
            )
            for metric in ("success", "final_success"):
                wins = sum(a[metric] and not b[metric] for a, b in trials)
                losses = sum(b[metric] and not a[metric] for a, b in trials)
                values = {
                    "patch": _mean([a for a, _ in trials], metric),
                    "shooting": _mean([b for _, b in trials], metric),
                    "delta": (wins - losses) / len(trials),
                    "patch_only": wins,
                    "shooting_only": losses,
                    "ties": len(trials) - wins - losses,
                }
                for prefix, value in values.items():
                    row[prefix + "_" + metric] = value if row["available"] else None
            yield row
