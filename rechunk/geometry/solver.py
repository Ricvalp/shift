"""One query, one teacher, including all numerical rejections."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .continuation import continuation
from .derivatives import Derivatives
from .direct import direct
from .linear import Failure, checked
from .options import Options
from .system import System


@dataclass
class Result:
    ok: bool
    reason: str
    u: np.ndarray | None
    diagnostics: dict
    samples: list[dict]


def solve(
    step,
    h0,
    expert_prefix,
    prefix,
    expert_u,
    method="lift",
    *,
    bounds=None,
    device="cpu",
    options=Options(),
    rows=None,
    weights=None,
    grid=None,
):
    """Solve in given standardized coordinates, with full-history validation.

    Inputs are arrays (history,), (K,a), (K,a), (B,a). The callable maps two
    flat double tensors to the next full double history. Bounds apply to the
    correction and weights are stage diagonals of W, prior to taking roots.
    """
    import torch

    start = perf_counter()
    if method not in {"lift", "fixed", "direct"}:
        raise ValueError(f"unknown geometric teacher {method!r}")
    h, p0, p1, expert = (
        np.asarray(x, dtype=np.float64) for x in (h0, expert_prefix, prefix, expert_u)
    )
    if h.ndim != 1 or p0.ndim != 2 or p0.shape != p1.shape or expert.ndim != 2:
        raise ValueError("invalid input dimensions")
    B, a = expert.shape
    if not (a > 0 and B >= 2 and len(h) > a and len(p0) > 0 and p0.shape[1] == a):
        raise ValueError("inconsistent action or history dimensions")
    if bounds is not None:
        lower, upper = [
            np.broadcast_to(np.asarray(x, dtype=np.float64), expert.shape) for x in bounds
        ]
        if not np.all(lower < upper):
            raise ValueError("bounds must have positive width")
        bounds = lower, upper
    if grid is not None:
        grid = tuple(float(s) for s in grid)
        if (
            method == "direct"
            or not grid
            or grid[0] != 0
            or grid[-1] != 1
            or not np.all(np.diff(grid) > 0)
        ):
            raise ValueError("grid requires a lift and increasing s values from 0 to 1")
    rows = np.arange(len(h)) if rows is None else np.asarray(rows)
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or len(np.unique(rows)) != len(rows)
        or np.any(rows < 0)
        or np.any(rows >= len(h))
    ):
        raise ValueError("rows must be distinct endpoint indices")
    weights = np.broadcast_to(
        np.asarray(1 / B if weights is None else weights, dtype=np.float64), (B, len(h) + a)
    )
    if not (np.all(weights > 0) and np.all(np.isfinite(weights))):
        raise ValueError("all weights must be positive finite numbers")

    log = dict(
        method=method,
        options=asdict(options),
        weights=weights,
        device=str(device),
        dtype="float64",
        model_calls=0,
        derivative_calls=0,
    )
    samples = []
    try:
        # Forward AD stays active under no_grad. Do not retain reverse graphs.
        with (
            torch.no_grad(),
            torch.autocast(torch.device(device).type, enabled=False),
            np.errstate(over="raise", divide="raise", invalid="raise"),
        ):
            for x in (h, p0, p1, expert):
                checked(x)
            ad = Derivatives(step, h, p0, p1, weights, device, options.jac_chunk, log)
            sys = System(ad, expert, rows, bounds, options, method, samples)
            u = direct(sys) if method == "direct" else continuation(sys, grid)
            result = Result(True, "ok", u, log, samples)
    except Failure as exc:
        log["failure"] = exc.details
        result = Result(False, exc.reason, None, log, samples)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        log["failure"] = {"detail": str(exc)}
        result = Result(
            False,
            "nonfinite" if isinstance(exc, FloatingPointError) else "conditioning",
            None,
            log,
            samples,
        )
    log.update(seconds=perf_counter() - start, ok=result.ok, reason=result.reason)
    return result
