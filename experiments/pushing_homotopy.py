"""Reconstruct selected exact PATCH lifts for illustration, separate from plotting.

Explicit replay only. Read the original four-command prefix and eight-command
block. The extended expert suffix is never part of the continuation problem.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rechunk.artifacts import receipt
from rechunk.io import atomic, digest, read_json, sha256, write_json

SOURCE = Path("runs/pushing-full")
OUTPUT = Path("results/paper/transport/traces")
EXAMPLES = (62, 160)


def archived(root, number):
    manifest = read_json(root / "manifest.json")
    cfg = manifest["cfg"]
    exact = root / "exact"
    base = root / "base"
    stage = read_json(exact / "run.json")
    base_done = receipt(base, read_json(base / "run.json")["id"])
    exact_done = receipt(exact, stage["id"])
    if (
        (manifest["experiment"], manifest["profile"], manifest["seed"]) != ("pushing", "full", 3321)
        or (cfg["K"], cfg["B"], cfg["H"]) != (4, 8, 16)
        or stage["cfg"] != cfg
        or stage["cell"] != "exact"
        or exact_done["parents"] != {"base": base_done["checksum"]}
        or "data.npz" not in base_done["files"]
        or not {"proposals.json", "candidates.jsonl", "run.json"} <= exact_done["files"].keys()
        or exact_done["files"]["proposals.json"] != base_done["files"]["proposals.json"]
    ):
        raise ValueError("Inconsistent Experiment 1B source")
    with (exact / "candidates.jsonl").open() as f:
        (entry,) = (a for a in map(json.loads, f) if a["id"] == f"lift-{number}")
    (spec,) = (p for p in read_json(exact / "proposals.json") if p["id"] == number)
    label = entry["value"]
    if (
        entry["hash"] != digest(label)
        or not label["accepted"]
        or label["method"] != "lift"
        or label["condition"] != "natural"
        or any(spec[k] != label[k] for k in ("id", "condition", "time"))
        or any(label["diagnostics"]["target_drift"])
    ):
        raise ValueError("Expected an accepted natural-prefix lift with a fixed target")
    t, k, b = spec["time"], cfg["K"], cfg["B"]
    q = t + k
    with np.load(base / "data.npz", allow_pickle=False) as data:
        x = data["x"][0, t : q + b + 1]
        u = data["u"][0, t : q + b]
    np.testing.assert_allclose(x[k], label["anchor"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(x[-1], label["diagnostics"]["target"], atol=1e-12, rtol=0)
    meta = dict(
        source=str(root),
        seed=manifest["seed"],
        proposal=number,
        condition=spec["condition"],
        time=t,
        K=k,
        B=b,
        solver=cfg["solver"],
        method=label["method"],
        manifest_sha256=sha256(root / "manifest.json"),
        label_hash=entry["hash"],
        base_receipt=base_done["checksum"],
        exact_receipt=exact_done["checksum"],
        archived_accepted_steps=label["diagnostics"]["accepted_steps"],
    )
    return x, u, np.asarray(spec["prefix"]), label, meta


def reconstruct(root, out, number):
    from rechunk.geometry import Options
    from rechunk.geometry.continuation import continuation
    from rechunk.recovery import pushing
    from rechunk.recovery.transport import MarkovSystem, dynamics

    dest = out / f"push-{number}"
    if dest.exists() or dest.resolve().is_relative_to(root.resolve()):
        raise FileExistsError("Choose a fresh reconstruction folder outside the experiment")
    x, u, prefix, label, info = archived(root, number)
    k, b = info["K"], info["B"]
    archived_actions = np.asarray(label["actions"])[:b]
    dyn = dynamics(pushing)
    opts = Options(**info["solver"])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        system = MarkovSystem(
            dyn,
            np.asarray(label["anchor"]),
            np.asarray(label["query"]),
            u[k:],
            None,
            "lift",
            opts,
            source=(x[0], u[:k], prefix),
        )
        # Stop on the same s samples as for the pendulum. This changes adaptive
        # step sizes, so compare the re-integrated solution to the saved one.
        grid = np.linspace(0.0, 1.0, 101)
        continuation(system, grid)
        s = np.array([a["s"] for a in system.samples])
        actions = np.stack([a["u"] for a in system.samples])
        if not np.array_equal(s, grid) or actions.shape != (len(s), b, 2):
            raise ArithmeticError("Missing or repeated continuation sample")
        # Only the prefixes interpolate linearly. h_s is the reached state.
        starts = np.stack([system.prefix(v)[1] for v in s])
        states = dyn.path(starts, actions)
        ref = dyn.path(np.asarray(label["query"]), archived_actions)
        residual = np.max(abs((states[:, -1] - x[-1]) / dyn.scale), axis=1)
        du = np.max(abs(actions[-1] - archived_actions))
        dx = np.max(abs((states[-1] - ref) / dyn.scale))
        np.testing.assert_allclose(states[0], x[k:], rtol=0, atol=1e-12)
        np.testing.assert_allclose(actions[0], u[k:], rtol=0, atol=1e-14)
        np.testing.assert_allclose(starts[-1], label["query"], rtol=0, atol=1e-12)
        if (
            not np.isfinite(actions).all()
            or not np.isfinite(states).all()
            or np.max(abs(actions)) > dyn.limit
            or np.max(residual) > opts.endpoint_tol
            or np.max(abs((ref[-1] - x[-1]) / dyn.scale)) > opts.endpoint_tol
        ):
            raise ArithmeticError("Incomplete, out-of-bounds or infeasible lift")
        # Consistency guard against a different solution branch. This does
        # not use local solver tolerance as a bound on global error.
        if max(du / dyn.limit, dx) > 1e-3:
            raise ArithmeticError(f"Different solution from saved lift? dU={du}, dX={dx}")
    info.update(
        dt=pushing.DT,
        state_scale=dyn.scale,
        action_limit=dyn.limit,
        requested_samples=len(s),
        reconstructed_steps=system.log["accepted_steps"],
        reconstructed_rejections=system.log["rejected_steps"],
        max_scaled_terminal_inf=float(residual.max()),
        max_abs_action_difference_m_s=float(du),
        max_scaled_state_difference=float(dx),
        generator_sha256=sha256(Path(__file__)),
    )
    dest.mkdir(parents=True, exist_ok=False)
    with atomic(dest / "lift.npz") as tmp:
        np.savez_compressed(
            tmp,
            s=s,
            states=states,
            actions=actions,
            target=x[-1],
            archived_actions=archived_actions,
            archived_states=ref,
            x0=x[0],
            expert_prefix=u[:k],
            query_prefix=prefix,
        )
    info["data_sha256"] = sha256(dest / "lift.npz")
    write_json(dest / "reconstruction.json", info)
    print(
        f"Push {number}: max scaled terminal error {residual.max():.3g}, "
        f"max archived command difference {du:.3g} m/s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--ids", nargs="+", type=int, choices=EXAMPLES, default=EXAMPLES)
    args = parser.parse_args()
    for example in args.ids:
        reconstruct(args.source, args.out, example)
