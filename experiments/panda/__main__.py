"""Run a PandaPickCube baseline without importing the simulator for CLI help."""

import argparse
from importlib.metadata import version
from pathlib import Path

from rechunk import tracking
from rechunk.artifacts import transaction
from rechunk.io import digest, sha256, write_json

HERE = Path(__file__).parent
DATA = HERE / "data"


def arguments(argv=None):
    cli = argparse.ArgumentParser(prog="python -m experiments.panda", description=__doc__)
    modes = cli.add_subparsers(dest="stage", required=True)
    collect = modes.add_parser("collect", help="Save successful scripted demonstrations")
    train = modes.add_parser("train", help="Fit on demonstrations and evaluate the final weights")
    evaluate = modes.add_parser("evaluate", help="Evaluate a saved policy on fresh starts")
    for mode in (collect, train, evaluate):
        mode.add_argument("--out", type=Path, required=True, help="New run directory")
        mode.add_argument("--workspace", choices=["demo", "playground"], default="demo")
        mode.add_argument("--episodes", type=int, default=64 if mode is collect else 16)
    collect.add_argument("--seed", type=int, default=11)
    train.add_argument("--seed", type=int, default=42, help="Weight initialization seed")
    train.add_argument("--steps", type=int, default=4000)
    train.add_argument("--lr", type=float, default=0.001)
    for mode in (train, evaluate):
        mode.add_argument("--data", type=Path, default=DATA / "panda.npz")
        mode.add_argument("--eval-seed", type=int, default=100, help="Reset and policy noise seed")
        mode.add_argument("--video", action="store_true", help="Render the first evaluation")
        mode.add_argument("--wandb", choices=tracking.MODES, default="disabled")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.episodes < 1:
        cli.error("--episodes must be positive")
    if args.stage == "train" and (args.steps < 1 or not 0 < args.lr < float("inf")):
        cli.error("--steps and --lr must be positive and finite")
    return args


def run_policy(args, run):
    import numpy as np
    import torch

    from rechunk.recovery.telemetry import session
    from . import panda
    from .flow import FlowPolicy

    torch.set_num_threads(1)
    torch.manual_seed(run["seed"])
    with np.load(args.data, allow_pickle=False) as data:
        examples = panda.windows(data)
    if not all(np.isfinite(x).all() for x in examples):
        raise ValueError("Nonfinite demonstration data")
    policy = FlowPolicy(examples)
    if args.stage == "evaluate":
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["inputs"] != run["inputs"]:
            raise ValueError("Scene or demonstrations changed since training")
        policy.load_state_dict(saved["weights"])
    with session(args.wandb, "panda", args.out, "panda-flow", args.stage, run) as log:
        if args.stage == "train":
            losses = policy.fit(examples, args.steps, args.lr, seed=run["sampling_seed"])
            if not np.isfinite(losses).all():
                raise FloatingPointError("Nonfinite flow loss")
            np.save(args.out / "loss.npy", losses)
            send = log.callback("training")
            for i in range(0, len(losses), 100):
                block = losses[i : i + 100]
                send(i + len(block), {"flow_mse": np.mean(block), "lr": args.lr})
            torch.save(
                {"weights": policy.state_dict(), "inputs": run["inputs"]}, args.out / "policy.pt"
            )
        paths = panda.evaluate(policy, args.episodes, args.eval_seed, args.workspace)
        if not all(np.isfinite(v).all() for v in paths.values()):
            raise FloatingPointError("Nonfinite evaluation trajectory")
        scores = panda.scores(paths)
        np.savez_compressed(args.out / "paths.npz", **paths)
        write_json(args.out / "scores.json", scores)
        log.metrics("evaluation", scores)
        print(scores)
        if args.video:
            movie = args.out / "panda.gif"
            panda.animate(paths, movie)
            if log.tracker:
                log.tracker.send(
                    lambda w, sdk: w.log({"motion/panda": sdk.Video(str(movie), format="gif")})
                )


def main(argv=None):
    args = arguments(argv)
    import numpy as np
    from . import panda

    inputs = {"scene": sha256(DATA / "scene.zip")}
    parents = {}
    if args.stage != "collect":
        tracking.preflight(args.wandb)
        inputs["data"] = sha256(args.data)
    if args.stage == "evaluate":
        parents["policy"] = sha256(args.checkpoint)
    run = dict(
        experiment="PandaPickCube",
        backend="native MuJoCo",
        cells={},
        seed=args.eval_seed if args.stage == "evaluate" else args.seed,
        sampling_seed=1,
        inputs=inputs,
        H=panda.HORIZON,
        K=panda.EXECUTE,
        control_seconds=0.02,
        steps_per_episode=panda.STEPS,
        source={p.name: sha256(p) for p in HERE.glob("*.py")},
        versions={name: version(name) for name in ("numpy", "torch", "mujoco", "pillow", "scipy")},
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    if args.stage != "collect":
        with np.load(args.data, allow_pickle=False) as data:
            if int(data["seed"]) == args.eval_seed:
                raise ValueError("Use an evaluation seed different from the collection seed")
            run["training_workspace"] = data["workspace"].item()
    with transaction(args.out, digest(run), run, parents, resume=False):
        if args.stage == "collect":
            from .collect import collect

            data = collect(args.episodes, args.seed, args.workspace)
            np.savez_compressed(args.out / "panda.npz", **data)
        else:
            run_policy(args, run)


if __name__ == "__main__":
    main()
