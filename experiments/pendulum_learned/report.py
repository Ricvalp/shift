"""Paired recovery counts from complete, JSON-decoded 1A attempt records."""

from collections import defaultdict

METHODS = ("unchanged", "shooting", "direct", "fixed", "lift", "constrained")


def _selected(rows, starts, horizons, restarts):
    """Verify every restart and select solely by model acceptance in restart order."""
    indexed = {}
    required = {
        "start",
        "method",
        "horizon",
        "restart",
        "radius",
        "one_step",
        "model_valid",
        "first",
        "valid",
        "reason",
    }
    for r in rows:
        if missing := required - r.keys():
            raise ValueError(f"Missing attempt fields {sorted(missing)}")
        key = r["start"], r["method"], r["horizon"], r["restart"]
        if any(type(r[k]) is not int for k in ("start", "horizon", "restart")):
            raise ValueError(f"Noninteger attempt index {key}")
        if r["method"] not in METHODS or type(r["radius"]) not in (int, float):
            raise ValueError(f"Invalid method or radius {key}")
        if key in indexed:
            raise ValueError(f"Duplicate attempt {key}")
        if type(r["model_valid"]) is not bool or type(r["first"]) is not bool:
            raise ValueError(f"Invalid acceptance flags {key}")
        if r["valid"] is not None and type(r["valid"]) is not bool:
            raise ValueError(f"Invalid physical audit {key}")
        if r["model_valid"] and type(r.get("delta")) is not int:
            raise ValueError(f"Missing upright-step gain {key}")
        indexed[key] = r

    selected = {m: {i: [] for i in starts} for m in METHODS}
    for i, start in starts.items():
        for method in METHODS:
            for h in horizons:
                found = False
                for j in range(restarts if method == "shooting" else 1):
                    key = i, method, h, j
                    r = indexed.pop(key, None)
                    if r is None:
                        raise ValueError(f"Missing attempt {key}")
                    if r["radius"] != start["radius"] or r["one_step"] != start["one_step_status"]:
                        raise ValueError(f"Start metadata mismatch {key}")
                    if r["first"] != (r["model_valid"] and not found):
                        raise ValueError(f"Wrong first accepted restart {key}")
                    if r["first"]:
                        selected[method][i].append(r)
                        found = True
    if indexed:
        raise ValueError(f"Unexpected attempt {next(iter(indexed))}")
    return selected


def _coverage(scope, method, selected, horizons):
    """A missing audit leaves a start unresolved unless another horizon verifies it."""
    recovered = set()
    accepted = useful = missing = 0
    for i, rows in selected.items():
        chosen = [r for r in rows if r["horizon"] in horizons]
        if scope == "first":
            chosen = chosen[:1]
        if not chosen:
            continue
        accepted += 1
        verified = [r for r in chosen if r["valid"]]
        if verified:
            recovered.add(i)
            useful += any(r["delta"] > 0 for r in verified)
        elif any(r["valid"] is None for r in chosen):
            missing += 1
    return dict(
        scope=scope,
        method=method,
        starts=len(selected),
        accepted=accepted,
        recovered=len(recovered),
        useful=useful,
        audit_missing=missing,
        failed_replay=accepted - len(recovered) - missing,
        recovered_pct=100 * len(recovered) / len(selected),
    ), recovered


def _paired(scope, comparator, recovered, ids):
    a = recovered["constrained"] & ids
    b = recovered[comparator] & ids
    return dict(
        scope=scope,
        comparator=comparator,
        starts=len(ids),
        constrained=len(a),
        baseline=len(b),
        both=len(a & b),
        constrained_only=len(a - b),
        baseline_only=len(b - a),
        neither=len(ids - a - b),
        gain_pp=100 * (len(a) - len(b)) / len(ids),
    )


def summarize(rows, bank, cfg):
    """Report one model. All rates and paired gains use every start in their stratum.

    The any and multi scopes retrospectively pool verified recoveries over horizons.
    The first scope commits to the shortest model-accepted horizon before replay.
    """
    starts = {s["start"]: s for s in bank["starts"]}
    if not starts or len(starts) != len(bank["starts"]) or any(type(i) is not int for i in starts):
        raise ValueError("Expected distinct integer start IDs")
    if any(type(s["episode_id"]) is not int for s in starts.values()):
        raise ValueError("Expected integer episode IDs")
    horizons, restarts = cfg["horizons"], cfg["restarts"]
    if not horizons or any(type(h) is not int or h < 1 for h in horizons):
        raise ValueError("Expected positive integer horizons")
    if list(horizons) != sorted(set(horizons)) or type(restarts) is not int or restarts < 1:
        raise ValueError("Expected increasing horizons and a positive restart count")
    selected = _selected(rows, starts, horizons, restarts)
    episodes = defaultdict(set)
    for i, s in starts.items():
        episodes[s["episode_id"]].add(i)

    scopes = {"any": horizons, "multi": [h for h in horizons if h > 1], "first": horizons}
    scopes.update({f"h{h}": [h] for h in horizons})
    tables = {"coverage": [], "paired": [], "episodes": []}
    for scope, hs in scopes.items():
        if not hs:
            continue
        recovered = {}
        for method in METHODS:
            counts, recovered[method] = _coverage(scope, method, selected[method], hs)
            tables["coverage"].append(counts)
        for comparator in ("shooting", "lift"):
            total = _paired(scope, comparator, recovered, set(starts))
            tables["paired"].append(total)
            for episode, ids in sorted(episodes.items()):
                group = _paired(scope, comparator, recovered, ids)
                others = set(starts) - ids
                tables["episodes"].append(
                    dict(
                        group,
                        episode_id=episode,
                        loo_starts=len(others),
                        loo_gain_pp=(
                            _paired(scope, comparator, recovered, others)["gain_pp"]
                            if others
                            else None
                        ),
                    )
                )
    return tables
