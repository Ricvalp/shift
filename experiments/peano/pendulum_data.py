"""Reconstruct the original exact teachers and build paired policy supervision."""

from collections import defaultdict

import numpy as np

from experiments.boundary import design, evaluate, history, store
from experiments.pendulum_students import evaluation, labels
from rechunk.io import atomic, digest, read_json, seed, write_csv, write_json

from .pendulum import LATE_RADII, PAIRED, TEACHERS, TIMES, B, pools


def prepare(cfg, dest):
    teacher = design.default_cfg(cfg["data_seed"])
    write_json(dest / "teacher.json", teacher)
    design.prepare({"cfg": teacher, "source": None}, dest)
    data = history.load_arrays(dest / "d3.npz")
    bank = read_json(dest / "bank.json")
    labels._check_demos(data, bank)
    # Each pilot anchor still exercises all eight starts and every shooting restart.
    ids = list(range(50)) if cfg["anchors"] == 50 else bank["focus"][: cfg["anchors"]]
    write_json(dest / "anchors.json", ids)


def teacher(root, task, dest):
    folder = root / "data"
    data = history.load_arrays(folder / "d3.npz")
    bank = read_json(folder / "bank.json")
    anchor = read_json(folder / "anchors.json")[task["slot"]]
    starts = [
        design.shifted(s, data, data, bank["envelope"])
        for s in bank["starts"]
        if s["anchor"] == anchor
    ]
    method = task["method"]
    meta = {"cfg": read_json(folder / "teacher.json")}
    rows = evaluate.teacher(
        meta,
        bank,
        design.cell("d3c3s3"),
        data,
        starts,
        [B],
        "methods" if method == "constrained" else "limits",
        [method],
    )
    store.save_rows(dest, rows)


def _records(path, method, anchor, bank, data):
    """The boundary import convention, with a separate shard per method."""
    records = iter(store.records(path))
    window = next(records, None)
    a = anchor * 8
    s = bank["starts"][a]
    i, t = s["episode"], s["time"]
    target = data["x"][i, t + B]
    if (
        window is None
        or window["kind"] != "window"
        or window["horizon"] != B
        or window["anchor"] != anchor
        or window["episode_id"] != s["episode_id"]
        or window["time"] != t
        or window["labels"] != 8
        or not np.array_equal(window["expert"], data["u"][i, t : t + B])
        or not np.array_equal(window["expert_states"], data["x"][i, t : t + B + 1])
        or not np.array_equal(window["target"], target)
    ):
        raise ValueError(f"Incorrect expert window in {path}")
    grouped = defaultdict(list)
    for row in records:
        if (
            row["kind"] != "proposal"
            or row["method"] != method
            or row["horizon"] != B
            or type(row["start"]) is not int
            or row["start"] // 8 != anchor
            or not row["eligible"]
            or not np.array_equal(row["recorded"], target)
            or not np.array_equal(row["target"], target)
        ):
            raise ValueError(f"Invalid proposal in {path}")
        s = bank["starts"][row["start"]]
        if any(row[k] != s[k] for k in (*labels._KEYS, "query")):
            raise ValueError(f"Unexpected teacher query in {path}")
        grouped[row["start"]].append(row)
    for j in range(a, a + 8):
        trials = grouped[j]
        choice = labels._decision(trials, 8 if method == "shooting" else 1)
        yield j, trials, choice


def _cohorts(cfg, packed):
    common = np.intersect1d(*(packed[f"{arm}_ids"] for arm in PAIRED))
    n_equal = min(len(packed[f"{arm}_ids"]) for arm in PAIRED)
    for pool, methods in pools(cfg):
        if pool == "control":
            continue
        for arm in methods:
            provider = labels._provider(arm)
            support = packed[f"{provider}_ids"]
            subset_seed = None
            if pool == "natural":
                ids = support
            elif pool == "matched":
                ids = packed["matched_ids"]
            elif pool == "pairwise":
                ids = common
            elif pool.startswith("equal-"):
                subset_seed = seed("equal-size", cfg["data_seed"], pool, arm)
                rng = np.random.default_rng(subset_seed)
                ids = np.sort(rng.choice(support, size=n_equal, replace=False))
            else:
                raise ValueError(f"Unknown pool {pool}")
            yield {
                "B": B,
                "pool": pool,
                "arm": arm,
                "provider": provider,
                "ids": ids.tolist(),
                "ids_sha256": digest(ids),
                "starts": len(ids),
                "anchors": len(np.unique(packed["anchor"][ids])),
                "episodes": len(np.unique(packed["episode_id"][ids])),
                "single_rows": len(ids) * B,
                "chunk_rows": len(ids),
                "subset_seed": subset_seed,
            }


def assemble(root, cfg, dest):
    folder = root / "data"
    data = history.load_arrays(folder / "d3.npz")
    bank = read_json(folder / "bank.json")
    anchors = read_json(folder / "anchors.json")
    if len(anchors) != cfg["anchors"] or len(set(anchors)) != len(anchors):
        raise ValueError("Missing or repeated teacher anchor")
    selected = {m: {} for m in TEACHERS}
    accepted, attempted = [], []
    for slot, anchor in enumerate(anchors):
        for method in TEACHERS:
            path = root / f"teachers/a{slot:02d}/{method}"
            for j, trials, chosen in _records(path, method, anchor, bank, data):
                # Shooting batches all restarts. Its cost is stored at restart zero.
                attempted.append(
                    dict(
                        method=method,
                        **{k: bank["starts"][j][k] for k in labels._KEYS},
                        attempts=len(trials),
                        seconds=sum(r["diagnostics"].get("seconds", 0) for r in trials),
                        model_valid=any(r["model_valid"] for r in trials),
                        accepted=chosen is not None,
                        restart=None if chosen is None else chosen["restart"],
                        reasons=[r["reason"] for r in trials],
                    )
                )
                if chosen is not None:
                    selected[method][j] = labels._label(
                        chosen, np.asarray(chosen["target"]), bank, B
                    )
                    accepted.append(
                        dict(
                            **attempted[-1],
                            actions_sha256=digest(chosen["actions"]),
                            states_sha256=digest(chosen["actual"]),
                            end_error=chosen["end_error"],
                            refined_miss=chosen["refined_miss"],
                        )
                    )
    packed = labels._pack(B, selected, bank, data)
    labels._validate_replays(packed)
    with atomic(dest / f"labels-{B}.npz") as path:
        np.savez_compressed(path, **packed)
    cohorts = list(_cohorts(cfg, packed))
    write_csv(dest / "attempts.csv", attempted)
    write_csv(dest / "labels.csv", accepted)
    write_csv(dest / "pools.csv", cohorts)
    write_json(dest / "pools.json", cohorts)


def examples(folder, task):
    (cohort,) = [
        row
        for row in read_json(folder / "pools.json")
        if (row["arm"], row["pool"]) == (task["arm"], task["pool"])
    ]
    ids = np.asarray(cohort["ids"], dtype=np.int64)
    arm, provider = cohort["arm"], cohort["provider"]
    with np.load(folder / f"labels-{B}.npz", allow_pickle=False) as arrays:
        support = arrays[f"{provider}_ids"]
        rows = np.searchsorted(support, ids)
        if (
            cohort["ids_sha256"] != digest(ids)
            or len(ids) != cohort["starts"]
            or not np.all(np.diff(ids) > 0)
            or np.any(rows >= len(support))
            or not np.array_equal(support[rows], ids)
        ):
            raise ValueError("Invalid subset of teacher labels")
        x = arrays["expert_x"][ids] if arm == "duplicate" else arrays[f"{provider}_x"][rows, :-1]
        u = arrays[f"{provider}_u"][rows] if arm in TEACHERS else arrays["expert_u"][ids]
        if arm != "duplicate" and not np.array_equal(x[:, 0], arrays["query"][ids]):
            raise ValueError("Mismatched policy start")
    if task["H"] == 1:
        return (x.reshape(-1, 2), u.reshape(-1, 1)), cohort
    return (x[:, 0].copy(), u), cohort


def _extend(cases, envelope):
    """Append extra late radii and equal-time phase controls on the same rays."""
    result = [dict(row, branch="original") for row in cases]
    anchors = {(r["episode"], r["time"]): r for r in cases if r["role"] == "anchor"}
    for row in cases:
        if row["role"] == "clean":
            continue
        # Both phases get the same 300-command deadline in this separate control.
        result.append(dict(row, branch="duration", steps=300, case=len(result)))
        if row["time"] == 350 and row["radius"] == 1.0:
            anchor = anchors[row["episode"], row["time"]]
            for radius in LATE_RADII:
                if radius in evaluation.RADII:
                    continue
                dq, dw = radius * row["dtheta"], radius * row["domega"]
                q, w = anchor["theta"] + dq, anchor["omega"] + dw
                if abs(w) > envelope:
                    raise ValueError("Invalid common disturbance direction")
                result.append(
                    dict(
                        row,
                        branch="late",
                        case=len(result),
                        radius=radius,
                        theta=q,
                        omega=w,
                        dtheta=dq,
                        domega=dw,
                    )
                )
    return result


def bank(root, cfg, dest):
    source = read_json(root / "data/bank.json")
    data = history.load_arrays(root / "data/d3.npz")
    cases = evaluation._cases(
        cfg["split"],
        cfg["eval_seed"],
        cfg["episodes"],
        data,
        source["tau"],
        source["envelope"],
        source["starts"],
    )
    cases = _extend(cases, source["envelope"])
    expert = evaluation._rollout(
        cases, lambda x: evaluation.plant.expert(x).astype(np.float32), 1, 1
    )
    for c in cases:
        score = evaluation._metrics(*evaluation._slice(expert, c["case"]))
        c.update({f"expert_{k}": value for k, value in score.items()})
    design_info = {
        "split": cfg["split"],
        "seed": cfg["eval_seed"],
        "episodes": cfg["episodes"],
        "source_bank": source["bank_id"],
        "anchors": list(TIMES),
        "radii": list(evaluation.RADII),
        "late_radii": list(LATE_RADII),
        "tau": source["tau"],
        "envelope": source["envelope"],
        "dt": evaluation.plant.DT,
        "steps": evaluation.STEPS,
        "hold_steps": evaluation.HOLD,
        "upright_degrees": 8,
        "torque_limit": evaluation.LIMIT,
        "cases": cases,
    }
    evaluation._save(dest, expert)
    write_csv(dest / "cases.csv", cases)
    write_json(dest / "bank.json", dict(design_info, bank_id=digest(design_info)))
