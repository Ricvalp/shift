"""Plan or submit independent PATCH experiments on Peano. Plans are read-only."""

import argparse
import os
from pathlib import Path

from . import design, pushing_paths, slurm


def _bounded(maximum):
    def parse(value):
        if not 1 <= int(value) <= maximum:
            raise argparse.ArgumentTypeError(f"Expected 1..{maximum}")
        return int(value)

    return parse


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)
    for action in ("plan", "submit"):
        p = cmds.add_parser(action, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument("study", choices=("pendulum", "pushing", "k8"))
        if action == "submit":
            p.add_argument("--out", type=Path, required=True, help="New run directory")
        else:
            p.add_argument("--json", action="store_true", help="Print all task definitions")
        p.add_argument("--profile", choices=("pilot", "full"), default="pilot")
        p.add_argument("--seeds", type=int, nargs="+", help="Paired policy fit seeds")
        p.add_argument("--data-seed", type=int, help="Pendulum dataset seed, independent of fits")
        p.add_argument("--confirm", action="store_true", help="Locked, held-out pushing evaluation")
        p.add_argument(
            "--constrained",
            action="store_true",
            help="Pushing: compare constrained PATCH, PATCH and CCIL-MS at three training radii",
        )
        followup = p.add_mutually_exclusive_group()
        followup.add_argument(
            "--paths-lock",
            type=Path,
            metavar="JSON",
            help="Confirm all five exact pushing outcomes from a frozen paths_lock selection",
        )
        followup.add_argument(
            "--retry-from",
            type=Path,
            metavar="RUN",
            help="Retry capped corrections from full constrained pushing at 512 and 2048 steps",
        )
        followup.add_argument(
            "--refit-from",
            type=Path,
            metavar="RETRY_RUN",
            help="Refit only constrained PATCH policies with newly accepted 512-step labels",
        )
        p.add_argument(
            "--intermediate",
            action="store_true",
            help="Pushing: compare repeating the initial correction with teaching the next replan",
        )
        p.add_argument(
            "--maneuver",
            choices=pushing_paths.NAMES,
            help="Single-demo pushing study with a common policy for each prediction length",
        )
        p.add_argument(
            "--prediction",
            type=int,
            choices=tuple(pushing_paths.LENGTHS),
            help="Policy chunk length H, required with --maneuver",
        )
        p.add_argument(
            "--horizons",
            type=int,
            nargs="+",
            choices=(8, 12, 16, 24, 32),
            help="Correction lengths B (24 and 32 require --maneuver and H=32)",
        )
        p.add_argument(
            "--shooting-horizon",
            type=int,
            choices=(8, 12, 16),
            help="Include the independently selected CCIL-MS horizon in confirmation",
        )
        p.add_argument("--geometries", nargs="+", choices=design.GEOMETRIES)
        p.add_argument("--kinds", nargs="+", choices=design.KINDS, help="Teacher dynamics")
        p.add_argument(
            "--shards",
            type=int,
            help="Proposal splits per teacher (8 for full maneuver runs, otherwise 4)",
        )
        p.add_argument("--partition", choices=design.GPU, default="gpuq", help="GPU jobs")
        p.add_argument("--cpu-partition", choices=design.GPU, default="gpuq", help="CPU-only jobs")
        p.add_argument("--cpu-workers", type=_bounded(32), default=16, help="CPU tasks per job")
        p.add_argument(
            "--gpu-workers", type=_bounded(8), default=4, help="Concurrent clients on one GPU"
        )
        p.add_argument(
            "--max-parallel", type=_bounded(1001), default=16, help="Per-array concurrency cap"
        )
        p.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
        p.add_argument(
            "--wandb-per-dataset",
            action="store_true",
            help="Pendulum only. Upload fit histories and the report in one W&B run per dataset",
        )
        p.add_argument("--project", default=os.environ.get("WANDB_PROJECT") or "shift")
    for action in ("status", "resume"):
        p = cmds.add_parser(action)
        p.add_argument("out", type=Path)
        if action == "status":
            p.add_argument(
                "--verify", action="store_true", help="Hash artifacts and require completion"
            )
    p = cmds.add_parser("worker", help="Internal compute-node entry point")
    p.add_argument("out", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("checksum")
    p.add_argument("index", type=int)
    return cli


def main():
    args = parser().parse_args()
    if args.action == "worker":
        from .worker import bundle

        return bundle(args.out, args.selection, args.checksum, args.index)
    if args.action == "status":
        return slurm.status(args.out.resolve(), args.verify)
    if args.action == "resume":
        return slurm.submit(args.out.resolve())
    plan = design.build(args)
    if args.action == "submit":
        return slurm.submit(args.out.resolve(), plan)
    if args.json:
        from rechunk.io import encode

        print(encode(plan))
    else:
        slurm.describe(plan)
        print("Read-only preview. No jobs submitted.")


if __name__ == "__main__":
    main()
