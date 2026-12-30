"""Ordered physical fill strips for at most 32 pendulum commands per direction.

No teacher state, targets, optimizer or proposal cache enters these calculations.
All curve coordinates are (unwrapped angle, angular speed / sqrt(g)). Plant
inputs, the inverse substep and public audit inputs are in physical units.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rechunk.recovery import pendulum as plant

G = 9.81
SQ = math.sqrt(G)
STEP = 0.01
LAMBDA = math.expm1(STEP * SQ)
INVERSE = 1 / (1 - LAMBDA)
RESIDUAL = 3e-14


class Indeterminate(ArithmeticError):
    """The numerical search lacks a reliable enclosure or a usable root."""


def rounding_guard(*values):
    """Local slack for interval arithmetic in binary64, separate from RK4 error.

    Use operand scales before subtraction. An ulp of the resulting small gap
    would miss cancellation when translating the inverse domain by a winding.
    This remains a numerical allowance, not a directed-rounding certificate.
    """
    if not all(map(math.isfinite, values)):
        raise Indeterminate("nonfinite enclosure arithmetic")
    return 16 * math.ulp(max(1.0, *map(abs, values)))


def supported():
    return (
        plant.G == G
        and plant.DT == 2 * STEP
        and np.array_equal(plant.STATE_SCALE, [1.0, SQ])
        and plant.ANGLE == 0
    )


def allowance(x, cap, n):
    """Numerical padding in scaled coordinates, not interval arithmetic.

    Pad each substep even for forward searches and propagate the inverse
    solve residual by 1/(1-lambda). Include the *whole* horizon for an early
    rounding error, the trigonometric argument and possible state growth.
    """
    t = n * 2 * STEP
    w = abs(x[1]) + t * (G + cap)
    magnitude = 1 + w + abs(x[0]) + t * w + cap
    rounding = 128 * math.ulp(1.0) * magnitude
    return (2 * n + 1) * (rounding + RESIDUAL) * INVERSE ** (2 * n + 1)


def _increment(q, w, u):
    # Scalar copy of the RK4 *increment* for the inverse solve and the
    # many scalar interpolation evaluations. public replays and forward
    # boundary knots use the original vectorized plant implementation.
    h = STEP
    k1 = u - G * math.sin(q)
    v2 = w + h / 2 * k1
    k2 = u - G * math.sin(q + h / 2 * w)
    v3 = w + h / 2 * k2
    k3 = u - G * math.sin(q + h / 2 * v2)
    v4 = w + h * k3
    k4 = u - G * math.sin(q + h * v3)
    return h / 6 * (w + 2 * v2 + 2 * v3 + v4), h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def inverse_substep(q, w, u):
    """Return preimage, measured scaled residual and iteration count."""
    a, b = q, w
    acceptable = None
    for it in range(1, 21):
        da, db = _increment(a, b, u)
        res = math.hypot((a - q) + da, ((b - w) + db) / SQ)
        # A polishing iterate reduces the staircase seen by the nested
        # angle / speed solves. Keep the smaller *measured* residual.
        if acceptable is not None:
            if res >= acceptable[1]:
                return *acceptable, it
            return (a, b), res, it
        if res <= RESIDUAL:
            acceptable = ((a, b), res)
        a, b = q - da, w - db
    raise Indeterminate("inverse substep residual")


def fill(n, cap, t, right=False):
    """Physical actions in chronological order, also for inverse integration."""
    if not 0 <= t <= n:
        raise ValueError("Fill outside [0,n]")
    j = math.floor(t)
    a = [cap] * j
    if j < n:
        a.append(max(-cap, min(cap, (2 * (t - j) - 1) * cap)))
        a.extend([-cap] * (n - j - 1))
    return a[::-1] if right else a


def _mix(u, v, t):
    # Convex combinations can overshoot an endpoint by one ulp in binary64.
    return [max(min(a, b), min(max(a, b), a + (b - a) * t)) for a, b in zip(u, v, strict=True)]


def _root(fun, target, lo, hi, left, right, tol, *, uncertainty=0.0):
    """Sign-bracketed scalar solve, secant proposal safeguarded by bisection.

    Only continuity and opposite signs are needed. Works at a domain endpoint.
    Returns the best sample and the final numerical bracket.
    """
    if left > target or right < target:
        raise Indeterminate("invalid scalar bracket")
    best, error = (lo, target - left) if target - left < right - target else (hi, right - target)
    for it in range(84):
        if error <= tol:
            break
        r = (target - left) / (right - left)
        t = lo + (hi - lo) * (0.5 if it % 2 else r)
        if not lo < t < hi:
            t = (lo + hi) / 2
            if t == lo or t == hi:
                break
        v = fun(t)
        if abs(v - target) < error:
            best, error = t, abs(v - target)
        if v < target:
            lo, left = t, v
        else:
            hi, right = t, v
    if error > max(tol * 10, 3e-12, uncertainty):
        raise Indeterminate("scalar root residual")
    return best, [lo, hi]


@dataclass(frozen=True)
class Edge:
    t: float
    speed: float
    lower: float
    upper: float
    error: float

    def summary(self):
        return dict(t=self.t, t_bracket=[self.lower, self.upper], w=self.speed, pad=self.error)


class Strip:
    def __init__(self, x, n, cap, backward=False):
        if n < 1 or n > 32 or cap <= 0 or not supported():
            raise ValueError("Unsupported strip assumptions")
        self.x, self.n, self.cap = tuple(map(float, x)), n, float(cap)
        self.backward = backward
        self.pad = allowance(self.x, self.cap, n)
        self.lipschitz = 4 * self.cap * LAMBDA * INVERSE ** (2 * n) / G
        self.work = dict(paths=0, substeps=0, inverse_iterations=0, max_inverse_residual=0.0)
        self.curve_points = {}
        self.edges = {}
        if backward:
            knots = [
                [self.evaluate(self.controls(side, t)) for t in range(n + 1)] for side in (0, 1)
            ]
        else:
            controls = np.array([self.controls(side, t) for side in (0, 1) for t in range(n + 1)])
            state = np.array(self.x)
            for actions in controls.T:
                state = plant.exact_step(state, actions[:, None])
            self.work["paths"] = len(state)
            self.work["substeps"] = 2 * n * len(state)
            knots = (state / plant.STATE_SCALE).reshape(2, n + 1, 2).tolist()
        self.angles = []
        for side in (0, 1):
            angles = [p[0] for p in knots[side]]
            if any(b <= a for a, b in zip(angles[:-1], angles[1:], strict=True)):
                raise Indeterminate("unresolved angular separation of knots")
            self.angles.append(angles)
            self.curve_points.update({(side, j): tuple(p) for j, p in enumerate(knots[side])})
            for t in (0, n):
                p = self.evaluate(self.controls(side, t))
                if math.dist(p, knots[side][t]) > self.pad:
                    raise Indeterminate("scalar and physical RK4 disagree")
                if math.dist(knots[0][t], knots[1][t]) > self.pad:
                    raise Indeterminate("boundary endpoint discrepancy")
        self.domain = self.angles[0][0], self.angles[0][-1]

    def evaluate(self, actions):
        q, w = self.x
        work = self.work
        work["paths"] += 1
        work["substeps"] += 2 * len(actions)
        if self.backward:
            for u in reversed(actions):
                for _ in range(2):
                    (q, w), res, it = inverse_substep(q, w, u)
                    work["inverse_iterations"] += it
                    work["max_inverse_residual"] = max(work["max_inverse_residual"], res)
        else:
            for u in actions:
                for _ in range(2):
                    dq, dw = _increment(q, w, u)
                    q += dq
                    w += dw
        return q, w / SQ

    def controls(self, side, t):
        return fill(self.n, self.cap, t, side)

    def curve(self, side, t):
        key = (side, t)
        if key not in self.curve_points:
            self.curve_points[key] = self.evaluate(self.controls(side, t))
        return self.curve_points[key]

    def edge(self, side, angle):
        """Numerical root and outward t bracket, also at or across a knot.

        Clamping outside the nominal domain only supplies a candidate. The
        bracket expands until the angle *with* uncertainty is on the other
        side, or until the t domain itself ends.
        """
        angles = self.angles[side]
        a = min(angles[-1], max(angles[0], angle))
        if (side, a) in self.edges:
            return self.edges[side, a]
        j = max(0, bisect_left(angles, a) - 1)

        def at(t):
            return self.curve(side, t)[0]

        t, _ = _root(at, a, j, j + 1, angles[j], angles[j + 1], 2e-15, uncertainty=self.pad)
        radius = max(1e-14, 3 * self.pad / (angles[j + 1] - angles[j]))
        for _ in range(60):
            lo, hi = max(0, t - radius), min(self.n, t + radius)
            if (lo == 0 or at(lo) < a - 2 * self.pad) and (
                hi == self.n or at(hi) > a + 2 * self.pad
            ):
                break
            radius *= 2
        else:
            raise Indeterminate("could not enclose boundary inversion")
        err = self.pad + self.lipschitz * max(hi - t, t - lo)
        edge = Edge(t, self.curve(side, t)[1], lo, hi, err)
        self.edges[side, a] = edge
        return edge

    def section(self, angle):
        lo, hi = self.edge(0, angle), self.edge(1, angle)
        if lo.speed - lo.error > hi.speed + hi.error:
            raise Indeterminate("reversed strip edges")
        return lo, hi

    def enclosure(self, lo, hi):
        """Outer speed range over a closed angle interval, including rounding."""
        guard = rounding_guard(lo, hi, *self.domain)
        lo, hi = lo - guard, hi + guard
        if lo > hi:
            raise Indeterminate("reversed angular interval")
        if hi < self.domain[0] - self.pad or lo > self.domain[1] + self.pad:
            return None
        a = self.edge(0, lo).lower
        b = self.edge(0, hi).upper
        c = self.edge(1, lo).lower
        d = self.edge(1, hi).upper
        if b < a or d < c:
            raise Indeterminate("empty parameter enclosure")
        lower = self.curve(0, (a + b) / 2)[1] - self.lipschitz * (b - a) / 2
        upper = self.curve(1, (c + d) / 2)[1] + self.lipschitz * (d - c) / 2
        gap_guard = rounding_guard(lower, upper, self.lipschitz)
        outer = lower - self.pad - gap_guard, upper + self.pad + gap_guard
        if outer[0] > outer[1]:
            raise Indeterminate("inconsistent speed enclosure")
        return outer

    def realize(self, angle, speed):
        """Interpolate L to R, restoring angle on a monotone segment each time."""
        left, right = self.section(angle)
        lower, upper = self.controls(0, left.t), self.controls(1, right.t)
        if speed <= left.speed:
            return lower, dict(t=0.0, bracket=[0.0, 0.0])
        if speed >= right.speed:
            return upper, dict(t=1.0, bracket=[1.0, 1.0])
        saved = {0.0: (lower, None), 1.0: (upper, None)}

        def along(t):
            u = _mix(lower, upper, t)
            a, w = self.evaluate(u)
            bracket = None
            if abs(a - angle) > 3e-15:
                if a < angle:
                    start, end = u, [self.cap] * self.n
                    lo, hi = a, self.domain[1]
                else:
                    start, end = [-self.cap] * self.n, u
                    lo, hi = self.domain[0], a
                z, bracket = _root(
                    lambda s: self.evaluate(_mix(start, end, s))[0],
                    angle,
                    0.0,
                    1.0,
                    lo,
                    hi,
                    3e-15,
                    uncertainty=self.pad,
                )
                u = _mix(start, end, z)
                w = self.evaluate(u)[1]
            saved[t] = (u, bracket)
            return w

        t, bracket = _root(
            along, speed, 0.0, 1.0, left.speed, right.speed, 5e-14, uncertainty=self.pad
        )
        u, angle_bracket = saved[t]
        return u, dict(t=t, bracket=bracket, angle_bracket=angle_bracket)


@lru_cache(maxsize=32)
def backward_strip(target, n, cap):
    """Process-local inverse cache keyed by terminal state, horizon and torque.

    Individual query results and solver outputs are never cached here.
    """
    return Strip(target, n, cap, backward=True)
