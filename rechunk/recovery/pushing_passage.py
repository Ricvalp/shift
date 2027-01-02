"""Virtual passage on the original planar push, in metres.

Two forbidden walls occupy [left, right] × ([top, ∞) ∪ (−∞, bottom]).
They only affect scoring. Contact with either wall fails the trial for
the T or the tool, independently of whether the goal pose is attained.
"""

from __future__ import annotations

import numpy as np

from . import pushing as p

_THICKNESS = 0.012
_MARGIN = 0.004
_GUARD = 1e-11  # metres, includes tolerance for replaying saved command endpoints
_BLOCK = 2048  # number of commands, independent of the batch and episode lengths
_RADII = np.r_[np.full(len(p.CENTERS), p.RADIUS), p.PUSHER_RADIUS]
_LEVERS = np.r_[np.linalg.norm(p.CENTERS, axis=1), 0.0]


def _distance(x0, y0, x1, y1, left, right, top):
    """Minimum distance between closed line segments and the upper wall.

    Disjoint segments achieve their minimum at a segment endpoint or wall
    corner (including the parallel case). If a segment intersects the wall
    with both endpoints outside, it must cross at least one vertical side.
    """

    def endpoint(x, y):
        dx = np.maximum(0, np.maximum(left - x, x - right))
        return dx**2 + np.maximum(top - y, 0) ** 2

    best = np.minimum(endpoint(x0, y0), endpoint(x1, y1))
    dx, dy = x1 - x0, y1 - y0
    length2 = dx**2 + dy**2
    for side in (left, right):
        rx, ry = side - x0, top - y0
        dot = rx * dx + ry * dy
        t = np.divide(dot, length2, out=np.zeros_like(dot), where=length2 > 0)
        t = np.clip(t, 0, 1)
        best = np.minimum(best, (rx - t * dx) ** 2 + (ry - t * dy) ** 2)
        spans = (dx != 0) & (np.minimum(x0, x1) <= side) & (np.maximum(x0, x1) >= side)
        hit = np.divide(rx, dx, out=np.zeros_like(dx), where=spans)
        intersects = spans & (hit * dy >= ry)
        best = np.where(intersects, 0, best)
    return np.sqrt(best)


def _sweep(states):
    """Disk centres and conservative radii on adjacent physics substeps.

    Between kicks, the integrator advances position and unwrapped angle
    linearly. A rotating disk centre deviates from its chord by at most
    |lever| Δθ²/8, the linear interpolation error bound from the second
    derivative on [0,1]. The tool moves on a straight segment.
    """
    angle = states[..., 4:5]
    c, s = np.cos(angle), np.sin(angle)
    a, b = p.CENTERS.T
    x = np.concatenate((states[..., 2:3] + c * a - s * b, states[..., :1]), axis=-1)
    y = np.concatenate((states[..., 3:4] + s * a + c * b, states[..., 1:2]), axis=-1)
    radii = _RADII + _GUARD + _LEVERS * np.diff(angle, axis=-2) ** 2 / 8
    return x, y, radii


def _gap(sweep, left, right, height, sign):
    # Reflect y to use the same calculation on the lower wall.
    x, y, radii = sweep
    distance = _distance(
        x[:, :-1], sign * y[:, :-1], x[:, 1:], sign * y[:, 1:], left, right, height
    )
    return (distance - radii).min(axis=(1, 2))


def _inputs(x, u):
    x, u = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if (
        u.ndim < 2
        or u.shape[-1] != 2
        or x.shape != (*u.shape[:-2], u.shape[-2] + 1, 8)
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
        or np.any(np.abs(u) > p.ACTION_LIMIT)
    ):
        raise ValueError("Expected finite (..., T+1, 8) states and (..., T, 2) applied commands")
    return x, u


def _trace(start, commands, end):
    frames = [start]
    actual, _ = p._step(start, commands, False, trace=frames)
    if not np.allclose(actual, end, atol=1e-12, rtol=0):
        raise ValueError("Saved states do not match exact substeps under the supplied commands")
    return _sweep(np.stack(frames, axis=1))


def design(expert_x, expert_u):
    """Tightest aperture giving the fixed demonstration 4 mm on each side.

    Freeze the slab halfway from the initial COM to the target, then solve
    each monotone clearance constraint independently. No policy data enter.
    """
    x, u = _inputs(expert_x, expert_u)
    x0, commands = p._reference()
    if not np.array_equal(u, commands) or not np.array_equal(x[0], x0):
        raise ValueError("Passage calibration requires the original pushing reference")
    middle = float(x0[2] + p.GOAL[0]) / 2
    left, right = middle - _THICKNESS / 2, middle + _THICKNESS / 2
    if not (x[0, 2] <= left and x[-1, 2] >= right and p.success(x[-1], p.GOAL)):
        raise ValueError("Reference must cross the slab and reach the original goal")
    sweep = _trace(x[:-1], u, x[1:])

    def height(sign):
        _, y, radii = sweep
        lo = float((sign * y).min())
        hi = float((sign * y).max() + radii.max() + 2 * _MARGIN)
        for _ in range(40):
            mid = (lo + hi) / 2
            if _gap(sweep, left, right, mid, sign).min() >= _MARGIN:
                hi = mid
            else:
                lo = mid
        return sign * hi

    return dict(left=left, right=right, bottom=height(-1), top=height(1), margin_m=_MARGIN)


def score(x, u, gate):
    """Score batched paths, including the first pose and all substeps.

    'crossed' requires the COM to start on the near side and finish on
    the far side. Combine with the goal test and no collision for success.
    'clearance_m' lower-bounds the minimum gap. Nonpositive values count
    as collisions, including any grazing motion we cannot certify as safe.
    """
    x, u = _inputs(x, u)
    left, right, bottom, top = (gate[key] for key in ("left", "right", "bottom", "top"))
    if not np.isfinite([left, right, bottom, top]).all() or left >= right or bottom >= top:
        raise ValueError("Expected ordered finite passage coordinates")

    def clearance(sweep):
        upper = _gap(sweep, left, right, top, 1)
        lower = _gap(sweep, left, right, -bottom, -1)
        return np.minimum(upper, lower)

    if u.shape[-2]:
        start, end = x[..., :-1, :].reshape(-1, 8), x[..., 1:, :].reshape(-1, 8)
        commands = u.reshape(-1, 2)
        gaps = np.empty(len(commands))
        for i in range(0, len(commands), _BLOCK):
            part = slice(i, i + _BLOCK)
            gaps[part] = clearance(_trace(start[part], commands[part], end[part]))
        gap = gaps.reshape(u.shape[:-1]).min(axis=-1)
    else:
        static = np.repeat(x.reshape(-1, 1, 8), 2, axis=1)
        gap = clearance(_sweep(static)).reshape(x.shape[:-2])
    if not np.isfinite(gap).all():
        raise FloatingPointError("Nonfinite passage clearance")
    return {
        "collision": gap <= 0,
        "crossed": (x[..., 0, 2] <= left) & (x[..., -1, 2] >= right),
        "clearance_m": gap,
    }
