"""Shared production geometric teachers, with dependency-free settings validation."""

from .options import Options


def __getattr__(name):
    if name in {"solve", "Result"}:
        from . import solver

        return getattr(solver, name)
    raise AttributeError(name)


__all__ = ["Options", "Result", "solve"]
