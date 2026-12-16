"""Portable, state-only Push-T interface. CLI/help/manifest imports use stdlib only."""

from .manifest import PHASES, load_selection


def add_parser(subparsers):
    from .cli import add_parser as register

    register(subparsers)


def __getattr__(name):
    if name in {"Data", "Episode"}:
        from . import records

        return getattr(records, name)
    if name in {"Sim", "branch"}:
        from . import sim

        return getattr(sim, name)
    raise AttributeError(name)


__all__ = ["add_parser", "load_selection", "PHASES", "Data", "Episode", "Sim", "branch"]
