"""Deterministic reaching task. No simulation or plotting at import time."""


def run(cfg, out):
    from .study import run_study

    run_study(cfg, out)


def plot(source, out):
    from .plots import render

    render(source, out)
