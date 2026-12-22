"""Paired, exact-dynamics ReCHUNK sensitivity test. Run with python -m experiments.pendulum_torque.

Keep this extension separately hashed so the frozen 61-condition study can still resume.
Only the corrective controller gains extra torque. Reuse its references, policy, protocol,
and all baseline outcomes without editing the original run.
"""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from rechunk import tracking
from rechunk.artifacts import Journal, receipt, transaction
from rechunk.geometry.continuation import continuation
from rechunk.geometry.linear import Failure, checked, inf
from rechunk.geometry.options import Options
from rechunk.io import code_id, digest, read_json, sha256, versions, write_csv
from rechunk.recovery import pendulum, swing, telemetry
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.transport import MarkovSystem, dynamics

CAP = 4.0
STAGE = "exact-lift-torque4"


class TorqueLift(MarkovSystem):
    """Use exactly the original rollout map in v = torque/3, with a larger box."""

    def require_bounds(self, v):
        peak = inf(v) * self.dyn.limit
        if peak > CAP:
            raise Failure("bounds", max_violation=peak - CAP)


def one_step_lower_bound(start):
    # Clip any candidate into the old interval. The distance to the target
    # changes by at most L times the excess torque, even across the angle cut.
    return (
        start["one_step_lower_bound"] - (CAP - pendulum.ACTION_LIMIT) * start["one_step_lipschitz"]
    )


def load_reference(root):
    """Require the original exact condition, including both verified stage receipts."""
    from importlib.metadata import version

    meta = read_json(root / "manifest.json")
    if (meta["experiment"], meta["profile"], meta["device"]) != ("pendulum", "full", "cpu"):
        raise ValueError("Expected the full CPU Pendulum study")
    if meta["code"] != code_id() or meta["dependencies"] != {
        **versions(),
        "pillow": version("pillow"),
    }:
        raise ValueError("Use the original baseline source and environment")
    if pendulum.ACTION_LIMIT != 3.0 or meta["cells"]["exact"] != {"kind": "exact"}:
        raise ValueError("This comparison requires the exact ±3 reference")
    meta["group"] = "pendulum-full-" + digest(meta)[:10]
    parents = {}
    for stage in ("base", "exact"):
        ident = digest([{**meta, "cell": stage}, parents])
        record = receipt(root / stage, ident)
        if record["parents"] != parents:
            raise ValueError(f"Stale {stage} reference")
        parents[stage] = record["checksum"]

    bank = read_json(root / "exact/bank.json")
    ref = {}
    with (root / "exact/candidates.jsonl").open() as f:
        for j, line in enumerate(f):
            entry = json.loads(line)
            if str(j) != entry["id"] or digest(entry["value"]) != entry["hash"]:
                raise ValueError(f"Invalid baseline journal row {j}")
            for row in entry["value"]:
                if row["method"] != "lift":
                    continue
                pair = (row["start"], row["horizon"])
                if row["start"] != j or pair in ref or row["restart"] != 0:
                    raise ValueError(f"Invalid lift attempt at {pair}")
                ref[pair] = row
    cfg = meta["cfg"]
    if len(bank["starts"]) != 400 or any(s["start"] != i for i, s in enumerate(bank["starts"])):
        raise ValueError("Expected the complete, ordered 400-start bank")
    if ref.keys() != {(i, h) for i in range(400) for h in cfg["horizons"]}:
        raise ValueError("Incomplete paired reference")
    with np.load(root / "base/data.npz", allow_pickle=False) as data:
        demo = {k: data[k] for k in ("x", "u", "train_ids")}
    if not np.all(np.abs(demo["u"]) <= pendulum.ACTION_LIMIT):
        raise ValueError("Reference violates the original action bounds")
    return meta, parents, bank, ref, demo


def _solve(plant, start, x, u, options):
    # Same continuation and nonlinear repair as transport.correct. Only the
    # physical bound checker on the MarkovSystem is different.
    system = None
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            system = TorqueLift(plant, x[0], start, u, x[-1], "lift", options)
            cmd = checked(continuation(system, None) * plant.limit)
            reason = "ok"
    except (Failure, FloatingPointError, np.linalg.LinAlgError) as err:
        reason = err.reason if isinstance(err, Failure) else type(err).__name__
        cmd = None
        if system is not None:
            system.log["detail"] = str(getattr(err, "details", err))
    diag = (
        {}
        if system is None
        else {k: v for k, v in system.log.items() if k not in ("trace", "spectrum")}
    )
    return cmd, reason, diag


def _init_worker(base, cfg, demo, epsilon, envelope):
    import torch

    global _inputs
    torch.set_num_threads(1)
    # Frozen Policy.__call__ still clips BC commands to the original limit.
    _inputs = cfg, demo, epsilon, envelope, pendulum.load(cfg, "bc", base)


def _evaluate(start):
    cfg, demo, epsilon, envelope, bc = _inputs
    q = np.array(start["query"])
    i, t = start["episode"], start["time"]
    if start["episode_id"] != demo["train_ids"][i]:
        raise ValueError("Anchor and episode ID disagree")
    plant = dynamics(pendulum)
    # Physical replay must accept the extra torque, including the branch
    # evaluator, which otherwise silently clips each command back to ±3.
    replay = replace(plant, limit=CAP)
    options = Options(**cfg["solver"])
    rows = []
    for h in cfg["horizons"]:
        x = demo["x"][i, t : t + h + 1]
        u = demo["u"][i, t : t + h]
        cmd, reason, diag = _solve(plant, q, x, u, options)
        info = dict(
            start=start["start"], horizon=h, method="lift", solver_reason=reason, diagnostics=diag
        )
        row = swing._attempt(
            replay, replay, q, x, u, cmd, info, epsilon, envelope, min(h, cfg["K"])
        )
        # The derivative diagnostics are normalized by the replay limit and
        # are redundant for exact vs exact. Never compare them across limits.
        for key in ("jac_true", "jac_error", "jac_relative"):
            row.pop(key, None)
        rows.append(row)
    playable = [r for r in rows if "actions" in r]
    if playable:
        prefixes = [np.zeros((0, 1))] + [np.asarray(r["actions"]) for r in playable]
        steps = cfg["frames"] - t
        counts, _ = swing.branches(replay, bc, q, prefixes, steps)
        for j, r in enumerate(playable, 1):
            r.update(delta=int(counts[j] - counts[0]), base_occupancy=float(counts[0] / steps))
    return rows


def paired_rows(bank, ref, journal):
    seen = set()
    for s in bank["starts"]:
        j = s["start"]
        for new in journal.rows[str(j)]:
            key = (j, new["horizon"])
            if key in seen or new["start"] != j:
                raise ValueError(f"Misaligned attempt {key}")
            seen.add(key)
            pair = dict(
                start=j,
                horizon=key[1],
                anchor=s["anchor"],
                radius=s["radius"],
                episode_id=s["episode_id"],
                time=s["time"],
            )
            for cap, r in ((3, ref[key]), (4, new)):
                if r["model_valid"] and r["valid"] is None:
                    raise ValueError(f"Missing physical replay at {cap}, {key}")
                recovered = r["model_valid"] and r["valid"]
                peak = inf(np.asarray(r["actions"])) if "actions" in r else None
                if peak is not None and (not np.isfinite(peak) or peak > cap):
                    raise ValueError(f"Illegal torque at {cap}, {key}")
                if recovered and (
                    peak is None
                    or not r["envelope_ok"]
                    or max(r["end_error"], r["refined_miss"]) > bank["epsilon"]
                ):
                    raise ValueError(f"Inconsistent audit at {cap}, {key}")
                fields = dict(
                    recovered=recovered,
                    useful=recovered and r["delta"] > 0,
                    reason=r["reason"],
                    peak=peak,
                    delta=r.get("delta"),
                    error=r.get("end_error"),
                    refined_miss=r.get("refined_miss"),
                )
                pair.update({f"{k}_{cap}": v for k, v in fields.items()})
            yield pair
    if seen != ref.keys():
        raise ValueError("Incomplete comparison")


def summarize(pairs):
    """Compare sets of starts, including gains AND losses when the numerical path changes."""
    horizons = sorted({r["horizon"] for r in pairs})
    for h in [*horizons, "any"]:
        group = [r for r in pairs if h == "any" or r["horizon"] == h]
        starts = {r["start"] for r in group}

        def ids(field, rows=group):
            return {r["start"] for r in rows if r[field]}

        old, new = ids("recovered_3"), ids("recovered_4")
        within = {r["start"] for r in group if r["recovered_4"] and r["peak_4"] <= 3}
        yield dict(
            horizon=h,
            starts=len(starts),
            recovered_3=len(old),
            recovered_4=len(new),
            rate_3=len(old) / len(starts),
            rate_4=len(new) / len(starts),
            gained=len(new - old),
            lost=len(old - new),
            gained_within_3=len((new - old) & within),
            useful_3=len(ids("useful_3")),
            useful_4=len(ids("useful_4")),
        )


def report(out, pairs, bank, demo, journal, bc, logger):
    rows = list(summarize(pairs))
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "summary.csv", rows)
    for row in rows:
        logger.metrics(f"recovery/{row['horizon']}", row)
        print(row, flush=True)
    for cap in (3, 4):
        logger.metrics(f"attempts/torque{cap}", Counter(r[f"reason_{cap}"] for r in pairs))
    for radius in sorted({p["radius"] for p in pairs}):
        subset = [p for p in pairs if p["radius"] == radius]
        logger.metrics(f"radius/{radius}", list(summarize(subset))[-1])
    # Illustrate the first newly recovered start at each horizon. For a failed
    # correction the original protocol immediately reverts to frozen BC.
    plant = dynamics(pendulum)
    for summary in rows[:-1]:
        h = summary["horizon"]
        case = next(
            (
                r
                for r in pairs
                if r["horizon"] == h
                and r["recovered_4"]
                and not r["recovered_3"]
                and r["reason_3"] == "bounds"
            ),
            None,
        )
        if case is None:
            continue
        j = case["start"]
        s = bank["starts"][j]
        i, t, q = s["episode"], s["time"], np.array(s["query"])
        actions = next(r["actions"] for r in journal.rows[str(j)] if r["horizon"] == h)
        fallback = [q]
        for _ in range(h):
            fallback.append(plant.step(fallback[-1], bc(fallback[-1])))
        tracks = {
            "Expert": demo["x"][i, t : t + h + 1],
            "Unchanged": plant.path(q, demo["u"][i, t : t + h]),
            "±3 (BC fallback)": np.stack(fallback),
            "±4 recovery": plant.path(q, np.asarray(actions)),
        }
        logger.movie(f"new-h{h}-s{j}", tracks, dt=pendulum.DT)
    clips = sorted((out / "motion").glob("*.npz"))
    if clips:
        write_gallery(out, out / "motion.html", clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/pendulum-full"))
    parser.add_argument("--out", type=Path, default=Path("runs/pendulum-torque4"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wandb", choices=tracking.MODES, default="disabled")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    root, out = args.source.resolve(), args.out.resolve()
    if args.workers < 1 or out.is_relative_to(root) or root.is_relative_to(out):
        parser.error("Use positive workers and separate input and output trees")
    meta, parents, bank, ref, demo = load_reference(root)
    cfg = meta["cfg"]
    spec = dict(
        kind="exact",
        method="lift",
        torque_limit=CAP,
        action_scale=3,
        expert_limit=3,
        policy_limit=3,
        extension_sha256=sha256(__file__),
    )
    info = dict(
        meta,
        profile="torque",
        cell=STAGE,
        cells={STAGE: spec},
        cfg={**cfg, **spec, "source_group": meta["group"]},
    )
    info["group"] = "pendulum-torque-" + digest([info, parents])[:10]
    ident = digest([info, parents])
    print(f"{info['group']} · {len(ref)} pairs · ±3 vs ±4 · {out}", flush=True)
    if args.plan:
        return
    if args.resume and (out / "DONE.json").exists():
        receipt(out, ident)
        print("Verified", out)
        return
    tracking.preflight(args.wandb)
    with transaction(out, ident, info, parents, args.resume):
        certs = [
            dict(
                start=s["start"],
                lower_bound=one_step_lower_bound(s),
                infeasible=one_step_lower_bound(s) > bank["epsilon"],
            )
            for s in bank["starts"]
        ]
        write_csv(out / "one-step.csv", certs)
        journal = Journal(out / "candidates.jsonl")
        pending = [s for s in bank["starts"] if str(s["start"]) not in journal.rows]
        with telemetry.session(args.wandb, "pendulum", out, info["group"], STAGE, info) as logger:
            logger.metrics(
                "protocol",
                dict(
                    one_step_infeasible=sum(r["infeasible"] for r in certs),
                    epsilon=bank["epsilon"],
                    envelope=bank["envelope"],
                ),
            )
            if pending:
                with ProcessPoolExecutor(
                    max_workers=args.workers,
                    mp_context=get_context("spawn"),
                    initializer=_init_worker,
                    initargs=(root / "base", cfg, demo, bank["epsilon"], bank["envelope"]),
                ) as pool:
                    for s, result in zip(pending, pool.map(_evaluate, pending), strict=True):
                        journal.get(str(s["start"]), lambda result=result: result)
                        n = len(journal.rows)
                        if n % 25 == 0 or n == 1:
                            print(f"{n}/{len(bank['starts'])} starts", flush=True)
                            logger.metrics("progress", dict(starts=n))
            pairs = list(paired_rows(bank, ref, journal))
            report(out, pairs, bank, demo, journal, pendulum.load(cfg, "bc", root / "base"), logger)


if __name__ == "__main__":
    main()
