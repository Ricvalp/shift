"""Supervision design. Only histories and H commands cross the learner boundary."""

import numpy as np
from ..io import digest


def validate_bank(cfg, attempts):
    expected = {
        (draw, c, method)
        for draw in range(cfg["proposals"])
        for c in cfg["conditions"]
        for method in ("direct", "lift")
    }
    expected.update((i, "shared", "ccil") for i in range(cfg["proposals"]))
    if cfg["fixed_diagnostic"]:
        expected.update((i, c, "fixed") for i in range(cfg["screen"]) for c in cfg["conditions"])
    queries = {}
    sources = {}
    for a in attempts:
        k = a["draw"], a["condition"], a["method"]
        if k not in expected or digest([a["proposal"], a["method"]]) != a["id"]:
            raise ValueError("Unexpected or duplicate attempt")
        expected.remove(k)
        if queries.setdefault(k[:2], a["proposal"]) != a["proposal"]:
            raise ValueError("Unmatched teacher queries")
        if sources.setdefault(a["draw"], a["t"]) != a["t"]:
            raise ValueError("Unmatched source times")
        if a["accepted"] and (a["label"] is None or a["reasons"]):
            raise ValueError("Invalid accepted supervision")
    if expected:
        raise ValueError("Missing supervision attempts")


def design(attempts, conditions, equal_count, key):
    """Stable ordering by draw keeps source histograms paired even when times repeat."""
    groups = {}
    seen = set()
    for a in attempts:
        if a["id"] in seen:
            raise ValueError("Duplicate label")
        seen.add(a["id"])
        if a["accepted"]:
            g = groups.setdefault((a["condition"], a["method"]), {})
            if a["proposal"] in g:
                raise ValueError("Duplicate teacher query")
            g[a["proposal"]] = a

    def ordered(rows):
        return sorted(rows, key=lambda a: a["draw"])

    ccil = ordered(groups.get(("shared", "ccil"), {}).values())
    yield "bc", "bc", []
    yield "ccil", "label", ccil
    yield "dup_ccil", "dup", ccil
    for cond in conditions:
        lift, direct = [groups.get((cond, k), {}) for k in ("lift", "direct")]
        common = set(lift) & set(direct)
        cohorts = {
            "attempt": dict(lift=ordered(lift.values()), direct=ordered(direct.values())),
            "paired": dict(
                lift=ordered(lift[i] for i in common), direct=ordered(direct[i] for i in common)
            ),
        }
        if equal_count:
            size = min(len(ccil), len(lift), len(direct))
            pools = dict(cohorts["attempt"], ccil=ccil)
            cohorts["count"] = {
                name: ordered(sorted(rows, key=lambda a: digest([key, "count", a["id"]]))[:size])
                for name, rows in pools.items()
            }
        for analysis, pools in cohorts.items():
            for method, rows in pools.items():
                stem = f"{cond}.{analysis}."
                yield stem + method, "label", rows
                if analysis != "paired" or method == "lift":
                    yield stem + "dup_" + method, "dup", rows
                if method == "lift":
                    yield stem + "copied", "copied", rows


def examples(ep, kind, rows):
    if not rows:
        return None
    h, c = [], []
    for a in rows:
        q = a["t"] + 4
        label = a["label"]
        h.append(ep.history(q) if kind == "dup" else label["h"])
        c.append(label["chunk"] if kind == "label" else ep.actions[q : q + 16])
    pair = np.asarray(h), np.asarray(c)
    if pair[0].shape != (len(h), 12) or pair[1].shape != (len(h), 16, 2):
        raise ValueError("Invalid training example shape")
    return pair


def exposure(extra):
    if extra is None:
        return "bc", 0
    data = np.column_stack((extra[0], extra[1].reshape(len(extra[1]), -1)))
    return digest(data), len(np.unique(data, axis=0))
