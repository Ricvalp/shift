"""CPU reference experiment. Importing the package schedules no calculations."""

from pathlib import Path


def run(cfg: dict, out: Path) -> None:
    from .study import run_study

    run_study(cfg, out)


def plot(source: Path, out: Path) -> None:
    from .report import render

    render(source, out)
