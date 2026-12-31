"""Measure pendulum model error and isolate target, activation and endpoint effects."""

import argparse
import os
from pathlib import Path

from rechunk.tracking import MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages",
        choices=("a", "b1", "b2", "b3"),
        nargs="+",
        help="A: frozen diagnostics, B1: targets, B2: activations, B3: endpoint ball",
    )
    parser.add_argument("--source", type=Path, default=Path("runs/pendulum-full"))
    parser.add_argument("--learned", type=Path, default=Path("runs/pendulum-learned"))
    parser.add_argument("--boundary", type=Path, default=Path("runs/boundary-full"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--profile",
        default="full",
        choices=("check", "full"),
        help="First archived anchor (8 starts) or all 50 (400 starts)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wandb", choices=MODES, default="disabled")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Read and verify source archives only, then display the work graph",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.out.resolve()
    for path in (args.source, args.learned, args.boundary):
        if out.is_relative_to(path.resolve()) or path.resolve().is_relative_to(out):
            parser.error("Choose disjoint input and output directories")
    if not args.plan:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"
    from .study import run

    run(args)


if __name__ == "__main__":
    main()
