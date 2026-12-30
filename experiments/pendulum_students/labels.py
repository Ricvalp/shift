"""Read-only import of frozen D=C=S=3 teachers for Pendulum 1C/1D.

Only stored proposals and demonstrations enter supervision. The recovery oracle,
continuation policy outcomes, reports and any downstream split are never read.
Indices are pre-action, increasing by (master start, command offset).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.boundary import design, history, store
from rechunk.io import atomic, digest, read_json, sha256, write_csv, write_json
from rechunk.recovery import pendulum as plant

METHODS = ("shooting", "direct", "lift", "constrained")
ARMS = (*METHODS, "duplicate", "copied")
POOLS = ("natural", "matched")
_CELL = "d3c3s3"
_STAGES = {"limits": METHODS[:3], "methods": METHODS[3:]}
_KEYS = ("start", "anchor", "episode_id", "time", "radius", "direction", "redraws")


def _check_manifest(meta):
    cfg = meta["cfg"]
    if (
        meta["schema"] != 1
        or meta["experiment"] != "pendulum-boundary"
        or meta["profile"] != "full"
        or meta["debug_start"] is not None
        or meta["horizons"] != design.HORIZONS
        or cfg["horizons"] != design.HORIZONS
        or cfg["frames"] != 500
        or cfg["batch"] != 512
        or cfg["bc_width"] != 128
        or cfg["bc_epochs"] != 100
        or cfg["bc_lr"] != 0.001
        or cfg["anchors"] != 50
        or cfg["directions"] != 2
        or cfg["radii"] != [0.5, 1, 2, 4]
        or cfg["restarts"] != 8
        or design.cell(_CELL).spec() not in meta["matrix"]
    ):
        raise ValueError("Expected the complete v1 Pendulum boundary study with D=C=S=3")


def snapshot(source: Path, *, labels: bool) -> dict:
    """Identify just the upstream parents used by this study, including file hashes."""
    source = Path(source)
    raw = sha256(source / "manifest.json")
    meta = read_json(source / "manifest.json")
    _check_manifest(meta)
    seen = {}

    def verify(expected, files, parents):
        name = expected["name"]
        task, done = store.ready(source, meta, name, seen)
        if task != expected or done["parents"] != parents or not set(files) <= done["files"].keys():
            raise ValueError(f"Wrong source task, parents or incomplete file inventory at {name}")
        return done

    prepare = verify(
        {"name": "prepare", "stage": "prepare"}, ("d3.npz", "bank.json", "inputs.json"), {}
    )
    parents = {"prepare": prepare["checksum"]}
    inputs = read_json(source / "prepare/inputs.json")
    bank = read_json(source / "prepare/bank.json")
    base_bank = {k: v for k, v in bank.items() if k not in ("focus", "bank_id")}
    if (
        digest(base_bank) != inputs["bank"]
        or inputs["d3"] != inputs["arrays"]
        or digest([inputs["bank"], inputs["arrays"]]) != bank["bank_id"]
    ):
        raise ValueError("Boundary bank does not match the recorded demonstrations")

    historical = meta["source"] is not None
    bc = verify(
        {"name": "bc/d3", "stage": "bc", "D": 3.0},
        ("model.pt", "origin.json" if historical else "fit.json"),
        parents,
    )
    checkpoint = bc["files"]["model.pt"]
    if historical:
        origin = read_json(source / "bc/d3/origin.json")
        legacy = inputs["manifest"]
        if (
            origin != {"checkpoint": checkpoint, "source": meta["source"]}
            or inputs["checkpoint"] != checkpoint
            or inputs["path"] != meta["source"]
            or legacy["experiment"] != "pendulum"
            or any(meta[k] != legacy[k] for k in ("seed", "cfg", "profile", "code"))
        ):
            raise ValueError("The archived BC parent does not match the original demonstrations")
    else:
        fit = read_json(source / "bc/d3/fit.json")
        if fit["seed"] != meta["seed"] or fit["kind"] != "bc" or fit["n_blocks"] != 8:
            raise ValueError("Inconsistent reconstructed BC lineage")

    if labels:
        spec = design.cell(_CELL)
        for stage in _STAGES:
            for a in range(50):
                task = {
                    "name": f"{stage}/{_CELL}/a{a:02d}",
                    "stage": stage,
                    "anchor": a,
                    "spec": spec.spec(),
                    "starts": list(range(8 * a, 8 * a + 8)),
                    "horizons": design.HORIZONS,
                    "methods": design.methods(stage, spec, a in bank["focus"]),
                }
                verify(task, ("records.jsonl.gz",), parents)
    if sha256(source / "manifest.json") != raw:
        raise ValueError("Boundary manifest changed during verification")
    return {
        "labels": labels,
        "manifest_sha256": raw,
        "bank_id": bank["bank_id"],
        "checkpoint": checkpoint,
        "data_seed": meta["cfg"]["data_seed"],
        "seed": meta["seed"],
        "receipts": {name: done["checksum"] for name, (_, done) in seen.items()},
        "files": {
            "d3.npz": prepare["files"]["d3.npz"],
            "bank.json": prepare["files"]["bank.json"],
            "model.pt": checkpoint,
        },
    }


def _array(values, shape, name):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}, expected finite {shape}")
    return a


def _check_demos(data, bank):
    design.check_master(data, bank)
    val_ids = data["val_ids"]
    if (
        data["train_ids"].shape != (8,)
        or val_ids.shape != (2,)
        or np.unique(np.concatenate([data["train_ids"], val_ids])).size != 10
        or data["val_u"].shape != (2, 499, 1)
        or np.max(np.abs(data["val_u"])) > 3
        or data["valid_continuation"].shape != (8, 499)
        or not data["valid_continuation"].all()
        or not np.array_equal(data["x_next"], data["x"][:, 1:])
        or not (np.isfinite(bank["envelope"]) and bank["envelope"] > 0)
    ):
        raise ValueError("Inconsistent or overlapping demonstration splits")


def _decision(rows, restarts):
    """Choose via model status alone. Never skip to a better audited restart."""
    ordered = sorted(rows, key=lambda a: a["restart"])
    if [a["restart"] for a in ordered] != list(range(restarts)):
        raise ValueError("Repeated or missing teacher restart")
    selected = None
    for a in ordered:
        if type(a["model_valid"]) is not bool or not (
            a["valid"] is None or type(a["valid"]) is bool
        ):
            raise ValueError("Invalid teacher validity status")
        if a["model_valid"] and selected is None:
            selected = a
        if a["first"] is not (a is selected):
            raise ValueError("Stored teacher selection is inconsistent with restart order")
    return selected if selected is not None and selected["valid"] else None


def _label(row, target, bank, B):
    """Check the selected exact teacher's trajectory and both endpoint audits."""
    u = _array(row["actions"], (B, 1), "torques")
    x = _array(row["actual"], (B + 1, 2), "physical trajectory")
    miss = x[-1] - target
    miss[0] = np.arctan2(np.sin(miss[0]), np.cos(miss[0]))
    distance = np.linalg.norm(miss / plant.STATE_SCALE)
    misses = _array(
        [distance, row["end_error"], row["model_miss"], row["refined_miss"]], (4,), "miss"
    )
    speeds = _array(
        [abs(x[:, 1]).max(), row["max_speed"], row["model_max_speed"], row["refined_max_speed"]],
        (4,),
        "speed",
    )
    if (
        not row["solver_ok"]
        or row["reason"] != "ok"
        or row["audit_reason"] != "ok"
        or not row["envelope_ok"]
        or not np.array_equal(row["query"], x[0])
        or not np.array_equal(row["predicted"], x)
        or np.max(abs(u)) > 3
        or row["peak"] != np.max(abs(u))
        or np.min(misses) < 0
        or np.max(misses) > bank["epsilon"]
        or not np.allclose(misses[:3], distance, atol=1e-13, rtol=0)
        or np.min(speeds) < 0
        or np.max(speeds) > bank["envelope"]
        or not np.all(speeds[:3] == speeds[0])
    ):
        raise ValueError(f"Invalid accepted teacher at start {row['start']}, B={B}")
    return x, u[:, 0]


def _shard(path, stage, a, horizons, bank, data):
    """Select all requested B values in one streaming pass over a single shard."""
    groups = defaultdict(list)
    windows = set()
    for r in store.records(path):
        B = r["horizon"]
        if B not in horizons:
            continue
        if r["kind"] == "window":
            s = bank["starts"][8 * a]
            i, t = s["episode"], s["time"]
            if (
                B in windows
                or r["anchor"] != a
                or r["time"] != t
                or r["episode_id"] != s["episode_id"]
                or r["labels"] != 8
                or not np.array_equal(r["expert"], data["u"][i, t : t + B])
                or not np.array_equal(r["expert_states"], data["x"][i, t : t + B + 1])
                or not np.array_equal(r["target"], data["x"][i, t + B])
            ):
                raise ValueError(f"Bad expert window at {path}, B={B}")
            windows.add(B)
            continue
        if r["kind"] != "proposal":
            raise ValueError(f"Unexpected record in {path}")
        if r["method"] not in _STAGES[stage]:
            continue
        j = r["start"]
        if type(j) is not int or j // 8 != a:
            raise ValueError(f"Teacher start outside anchor {a}")
        s = bank["starts"][j]
        target = data["x"][s["episode"], s["time"] + B]
        if (
            any(r[k] != s[k] for k in _KEYS)
            or not r["eligible"]
            or r["query"] != s["query"]
            or not np.array_equal(r["target"], target)
            or not np.array_equal(r["recorded"], target)
        ):
            raise ValueError(f"Mismatched query or target at {path}, start {j}, B={B}")
        groups[B, r["method"], j].append(r)
    if windows != set(horizons):
        raise ValueError(f"Missing expert windows at {path}")
    for B in horizons:
        for method in _STAGES[stage]:
            for j in range(8 * a, 8 * a + 8):
                trials = groups[B, method, j]
                winner = _decision(trials, 8 if method == "shooting" else 1)
                yield B, method, j, trials, winner


def _provider(arm):
    return arm if arm in METHODS else "constrained"


def _pack(B, selected, bank, data):
    """Compact arrays preserve the original master start IDs, including zero-yield pools."""
    starts = bank["starts"]
    n = len(starts)
    packed = {k: np.array([s[k] for s in starts]) for k in _KEYS}
    packed["query"] = np.asarray([s["query"] for s in starts])
    i, t = np.array([s["episode"] for s in starts]), packed["time"]
    idx = t[:, None] + np.arange(B)
    packed["expert_x"] = data["x"][i[:, None], idx]
    packed["expert_u"] = data["u"][i[:, None], idx, 0]
    common = set(range(n))
    for method in METHODS:
        records = selected[method]
        ids = sorted(records)
        common.intersection_update(ids)
        packed[f"{method}_ids"] = np.asarray(ids, dtype=np.int64)
        packed[f"{method}_x"] = np.array([records[j][0] for j in ids], dtype=float).reshape(
            -1, B + 1, 2
        )
        packed[f"{method}_u"] = np.array([records[j][1] for j in ids], dtype=float).reshape(-1, B)
    packed["matched_ids"] = np.asarray(sorted(common), dtype=np.int64)
    return packed


def _pool_rows(B, packed):
    for pool in POOLS:
        for arm in ARMS:
            provider = _provider(arm)
            ids = packed["matched_ids" if pool == "matched" else f"{provider}_ids"]
            n = len(ids)
            yield {
                "B": B,
                "pool": pool,
                "arm": arm,
                "provider": provider,
                "starts": n,
                "anchors": len(np.unique(packed["anchor"][ids])),
                "episodes": len(np.unique(packed["episode_id"][ids])),
                "single_rows": n * B,
                "chunk_rows": n,
                "ids_sha256": digest(ids),
            }


def _validate_replays(packed):
    # Re-check all pre-action/successor alignments at once. No new queries or labels.
    for method in METHODS:
        x = packed[f"{method}_x"]
        u = packed[f"{method}_u"]
        if len(x):
            nxt = plant.exact_step(x[:, :-1], u[..., None])
            if not np.allclose(nxt, x[:, 1:], rtol=0, atol=1e-12):
                raise ValueError(f"Misaligned physical state-action rows from {method}")


def _extract(source, dest, horizons, data, bank):
    accepted = {B: {m: {} for m in METHODS} for B in horizons}
    attempts, labels = [], []
    for stage in _STAGES:
        for a in range(50):
            name = f"{stage}/{_CELL}/a{a:02d}"
            for B, method, j, trials, winner in _shard(
                source / name, stage, a, horizons, bank, data
            ):
                common = dict(
                    B=B,
                    method=method,
                    shard=name,
                    **{k: bank["starts"][j][k] for k in _KEYS},
                )
                for r in trials:
                    attempts.append(
                        dict(
                            **common,
                            restart=r["restart"],
                            model_valid=r["model_valid"],
                            valid=r["valid"],
                            first=r["first"],
                            accepted=r is winner,
                            reason=r["reason"],
                            audit_reason=r.get("audit_reason"),
                            audit_error=r.get("audit_error"),
                        )
                    )
                if winner is None:
                    continue
                target = np.asarray(winner["target"])
                x, u = _label(winner, target, bank, B)
                accepted[B][method][j] = (x, u)
                labels.append(
                    dict(
                        **common,
                        restart=winner["restart"],
                        end_error=winner["end_error"],
                        refined_miss=winner["refined_miss"],
                        peak=winner["peak"],
                        actions_sha256=digest(winner["actions"]),
                        states_sha256=digest(winner["actual"]),
                    )
                )
    pools = []
    for B in horizons:
        packed = _pack(B, accepted[B], bank, data)
        _validate_replays(packed)
        with atomic(dest / f"labels-{B}.npz") as path:
            np.savez_compressed(path, **packed)
        pools.extend(_pool_rows(B, packed))
    write_csv(dest / "attempts.csv", attempts)
    write_csv(dest / "labels.csv", labels)
    write_csv(dest / "pools.csv", pools)
    write_json(dest / "pools.json", pools)


def import_bank(source: Path, dest: Path, snapshot: dict, horizons: list[int]) -> None:
    """Copy verified inputs and extract fixed-length teachers inside a stage transaction."""
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source.is_relative_to(dest) or dest.is_relative_to(source):
        raise ValueError("Keep the student and source trees separate")
    if (
        any(type(B) is not int or B not in design.HORIZONS for B in horizons)
        or len(set(horizons)) != len(horizons)
        or (horizons and not snapshot["labels"])
    ):
        raise ValueError("Expected unique verified boundary horizons")
    _import(source, dest, snapshot, horizons)


def _import(source, dest, expected, horizons):
    if snapshot(source, labels=expected["labels"]) != expected:
        raise ValueError("Teacher bank changed before import")
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected_hash in expected["files"].items():
        src = source / ("bc/d3" if name == "model.pt" else "prepare") / name
        with atomic(dest / name) as path:
            path.write_bytes(src.read_bytes())
            if sha256(path) != expected_hash:
                raise ValueError(f"Changed input {src}")
    data = history.load_arrays(dest / "d3.npz")
    bank = read_json(dest / "bank.json")
    _check_demos(data, bank)
    if history.fingerprints(data) != read_json(source / "prepare/inputs.json")["d3"]:
        raise ValueError("Imported archive changed")
    if horizons:
        _extract(source, dest, horizons, data, bank)
    if snapshot(source, labels=expected["labels"]) != expected:
        raise ValueError("Teacher bank changed during import")
    write_json(dest / "source.json", expected)


def examples(folder: Path, B: int, H: int, pool: str, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Return inputs (N,2) and physical labels (N,H) with stable paired row order."""
    if type(B) is not int or B < 1 or type(H) is not int or H not in (1, B):
        raise ValueError("Use H=1 or H=B, with positive B")
    if pool not in POOLS or arm not in ARMS:
        raise ValueError(f"Unknown pool or arm {pool}/{arm}")
    provider = _provider(arm)
    with np.load(Path(folder) / f"labels-{B}.npz", allow_pickle=False) as packed:
        support = packed[f"{provider}_ids"]
        ids = packed["matched_ids"] if pool == "matched" else support
        rows = np.searchsorted(support, ids)
        if (
            not np.all(np.diff(support) > 0)
            or not np.all(np.diff(ids) > 0)
            or np.any(rows >= len(support))
            or not np.array_equal(support[rows], ids)
            or np.any(ids < 0)
            or not np.array_equal(packed["start"][ids], ids)
        ):
            raise ValueError("Invalid or unpaired teacher IDs")
        x = packed["expert_x"][ids] if arm == "duplicate" else packed[f"{provider}_x"][rows, :-1]
        u = packed[f"{provider}_u"][rows] if arm in METHODS else packed["expert_u"][ids]
        x = _array(x, (len(ids), B, 2), "pre-action states")
        u = _array(u, (len(ids), B), "supervision")
        if np.any(np.abs(u) > 3):
            raise ValueError("Out-of-range teacher labels")
        if arm != "duplicate" and not np.array_equal(x[:, 0], packed["query"][ids]):
            raise ValueError("Teacher inputs are not the paired queries")
    if H == 1:
        return x.reshape(-1, 2), u.reshape(-1, 1)
    return x[:, 0].copy(), u
