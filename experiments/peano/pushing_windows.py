"""Audit the two training windows and measure their effect on autonomous success."""

from collections import defaultdict

import numpy as np

from rechunk.io import read_json
from rechunk.recovery.pushing import ACTION_LIMIT, DT
from rechunk.recovery.pushing_comparison import POLICY_PAIRS

from .pushing import WINDOWS, base_id


def check_rows(folder, mode, ids, accepted, expert, k, b, h):
    """Independently reconstruct each target from B commands and the expert timeline."""
    path = folder / "windows.npz"
    if not ids:
        if path.exists():
            raise ValueError(f"Unexpected training windows for a BC fallback at {folder}")
        return
    n = len(ids)
    with np.load(path, allow_pickle=False) as archive:
        q, x, u = archive["q"], archive["x"], archive["u"]
        if (
            mode not in WINDOWS
            or not np.array_equal(archive["ids"], np.tile(ids, 2))
            or q.shape != (2 * n,)
            or x.shape != (2 * n, 8)
            or u.shape != (2 * n, h, 2)
            or not np.isfinite(x).all()
            or not np.isfinite(u).all()
            or np.max(np.abs(u)) > ACTION_LIMIT
        ):
            raise ValueError(f"Invalid training window arrays at {folder}")
    for i, proposal in enumerate(ids):
        row = accepted[proposal]
        start = row["time"] + k
        correction = np.asarray(row["actions"])[:b]
        for j in (i, i + n):
            lag = k if j >= n and mode == "intermediate" else 0
            query = row["replan_query"] if lag else row["query"]
            target = np.concatenate((correction[lag:], expert[start + b : start + lag + h]))
            if (
                q[j] != start + lag
                or not np.array_equal(x[j], query)
                or not np.array_equal(u[j], target)
            ):
                raise ValueError(f"Misaligned training example {proposal} at {folder}")


def effects(rows):
    """Within each seed compute both gains and their paired difference before averaging."""
    by_cell = defaultdict(dict)
    for r in rows:
        mode = r["supervision"]
        if mode not in WINDOWS:
            continue
        key = (r["seed"], r["kind"], r["B"], r["geometry"], r["split"])
        pair = r["policy"], mode
        if pair in by_cell[key]:
            raise ValueError(f"Repeated supervision result for {key} {pair}")
        by_cell[key][pair] = r

    for (seed, kind, b, geom, split), cell in by_cell.items():
        # A separately tuned shooting horizon can have no corresponding PATCH fit.
        if all(policy == "Shooting" for policy, mode in cell):
            continue
        if len({r["trials"] for r in cell.values()}) != 1:
            raise ValueError("Unpaired evaluation populations")
        for pool, names in POLICY_PAIRS.items():
            meta = {
                "seed": seed,
                "kind": kind,
                "B": b,
                "geometry": geom,
                "split": split,
                "pool": pool,
                "trials": next(iter(cell.values()))["trials"],
            }
            gains = []
            for method, policy in zip(("PATCH", "CCIL-MS"), names, strict=True):
                if any((policy, m) not in cell for m in WINDOWS):
                    raise ValueError(f"Incomplete supervision pair for {policy}")
                original, shifted = (cell[policy, m] for m in WINDOWS)
                if any(original[f] != shifted[f] for f in ("labels", "fallback")):
                    raise ValueError("Changed supervision cohort")
                gain = {
                    "delta_" + event: shifted[event] - original[event]
                    for event in ("success", "final_success")
                }
                gains.append(gain)
                yield dict(**meta, effect=method, fallback=original["fallback"], **gain)
            yield dict(
                **meta,
                effect="interaction",
                fallback=any(cell[name, "repeat"]["fallback"] for name in names),
                **{f: gains[0][f] - gains[1][f] for f in gains[0]},
            )


def contact_trial(root, seed):
    """Fixed positive-y disturbance, zero x, first draw, chosen independent of results."""
    base = root / base_id(seed)
    groups = read_json(base / "handoffs.json")
    group = next(i for i, (phase, _, _) in enumerate(groups) if phase == "contact")
    _, q, rows = groups[group]
    y = max(r["dy"] for r in rows if r["type"] == "controlled")
    i = next(
        i
        for i, r in enumerate(rows)
        if r["type"] == "controlled" and r["dx"] == 0 and r["dy"] == y and r["draw"] == 0
    )
    with np.load(base / "data.npz", allow_pickle=False) as data:
        expert, goal = data["x"][0, q:], data["goal"]
    return group, i, expert, goal


def movies(root, config, tasks, logger):
    """Replay the same contact trial for both methods and windows using saved states."""
    seed = config["seeds"][0]
    group, i, expert, goal = contact_trial(root, seed)
    files = {
        (t["kind"], t["B"], t["policy"], t["supervision"]): root / t["id"]
        for t in tasks
        if t["seed"] == seed and t["policy"] in POLICY_PAIRS["all"]
    }
    for kind in config["kinds"]:
        for b in config["horizons"]:
            tracks = {"Expert": expert}
            for mode in WINDOWS:
                for method, name in zip(("PATCH", "CCIL-MS"), POLICY_PAIRS["all"], strict=True):
                    folder = files[kind, b, name, mode]
                    suffix = " (BC)" if read_json(folder / "cohort.json")["fallback"] else ""
                    with np.load(folder / f"eval-{group}.npz", allow_pickle=False) as clip:
                        tracks[f"{method} · {mode}{suffix}"] = clip["x"][i]
            logger.movie(f"contact-{kind}-b{b}-s{seed}", tracks, goal=goal, dt=DT)
