"""Render only recorded poses, in a process separate from the CUDA training task."""

import argparse
from pathlib import Path

import numpy as np

from rechunk.io import atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from . import panda

    if args.out.suffix != ".gif" or args.out.exists():
        parser.error("Choose a new GIF file")
    with np.load(args.poses, allow_pickle=False) as archive, atomic(args.out) as temp:
        panda.animate(archive, temp)


if __name__ == "__main__":
    main()
