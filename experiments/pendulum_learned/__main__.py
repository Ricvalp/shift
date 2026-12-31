"""Compare constrained PATCH to shooting and the other 1A teachers on frozen learned dynamics."""

import argparse
import os
from pathlib import Path

from rechunk.tracking import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/pendulum-full"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--profile",
        default="full",
        choices=("check", "full"),
        help="First archived anchor (8 starts) or all 50 (400 starts)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("ccil", "standard", "multistep"),
        help="Restrict the models. Default runs all three in order.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wandb", choices=MODES, default="disabled")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Verify inputs and print the work plan without starting any runs",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    source, out = args.source.resolve(), args.out.resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        parser.error("Choose disjoint source and output directories")
    if args.only and len(args.only) != len(set(args.only)):
        parser.error("Duplicate --only model")
    if not args.plan:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"
    from .study import run

    run(args)


if __name__ == "__main__":
    main()
