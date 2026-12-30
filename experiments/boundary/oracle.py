"""Offline pendulum reachability under a physical torque box.

This module accepts no teacher, learned model, warm start or BC. See
docs/pendulum_oracle.md for the discrete strip argument and numerical limits.
It deliberately reports numerical exclusions, never interval certificates.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from rechunk.recovery import pendulum as plant

from .oracle_strip import (
    INVERSE,
    SQ,
    Indeterminate,
    Strip,
    _root,
    allowance,
    backward_strip,
    rounding_guard,
    supported,
)

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
EVENTS = ("equality", "tolerance", "full")


def _wrapped(a, w):
    return math.hypot(math.atan2(math.sin(a), math.cos(a)), w)


def _scaled(state):
    return float(state[0]), float(state[1] / SQ)


def _state(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (2,) or not np.isfinite(x).all():
        raise ValueError("Expected finite physical (theta,omega)")
    return tuple(map(float, x))


def _validate(q, target, n, cap, eta, envelope, budget, equality_tol):
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Expected a positive horizon")
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected a nonnegative subdivision budget")
    if not all(map(math.isfinite, (cap, eta, envelope, equality_tol))):
        raise ValueError("Nonfinite oracle settings")
    if min(cap, eta) < 0 or min(envelope, equality_tol) <= 0:
        raise ValueError("Invalid torque, endpoint tolerance, envelope or equality test")
    return _state(q), _state(target)


def _tangent(x, u, cap):
    """Check that the admissible image cone covers R² at this witness."""
    a, b = plant.exact_jac(x[:-1], u[:, None])
    columns = []
    m = np.diag(1 / plant.STATE_SCALE)
    for i in reversed(range(len(u))):
        columns.append((m @ b[i])[:, 0])
        m = m @ a[i]
    columns = np.array(columns[::-1])
    slack = 1e-10 * max(1.0, cap)
    # Strictly interior commands give both generators. At active upper
    # (lower) bounds only the negative (positive) column is admissible.
    rays = np.concatenate((columns[u < cap - slack], -columns[u > -cap + slack]))
    if len(rays) < 2:
        return dict(all_velocities=False, gap=None, slack=slack)
    angles = np.sort(np.arctan2(rays[:, 1], rays[:, 0]))
    gap = float(np.diff(np.r_[angles, angles[0] + math.tau]).max())
    return dict(all_velocities=gap < math.pi - 1e-10, gap=gap, slack=slack)


@dataclass
class _Audit:
    q: tuple
    target: tuple
    n: int
    cap: float
    eta: float
    envelope: float
    tol: float
    budget: int
    equality_only: bool
    out: dict = field(default_factory=dict)
    work: dict = field(
        default_factory=lambda: dict(
            replays=0,
            refined_replays=0,
            derivative_steps=0,
            subdivisions=0,
        )
    )

    def __post_init__(self):
        self.out.update(
            query=list(self.q),
            target=list(self.target),
            cap=self.cap,
            B=self.n,
            eta=self.eta,
            envelope=self.envelope,
            equality_tol=self.tol,
            budget=self.budget,
            evidence="numerical",
            equality="unresolved",
            tolerance="unresolved",
            full="unresolved",
            interior=False,
            tangent=None,
            tangent_consistent=None,
            borderline=False,
            budget_limited=False,
            work=self.work,
            witnesses={},
            branches=[],
            winding=None,
        )

    def branch(self, k):
        row = dict(winding=k, equality="unresolved", tolerance="unresolved", best_error=None)
        self.out["branches"].append(row)
        return row

    def replay(self, u, row, *, interior=False):
        """Always check the proposed chronological actions using original RK4."""
        u = np.asarray(u, dtype=float)
        peak = float(np.max(np.abs(u)))
        if u.shape != (self.n,) or not np.isfinite(u).all() or peak > self.cap:
            raise Indeterminate("invalid proposed fill actions")
        self.work["replays"] += 1
        path = [np.array(self.q)]
        for a in u:
            path.append(plant.exact_step(path[-1], np.array([a])))
        x = np.asarray(path)
        a, w = _scaled(x[-1] - self.target)
        k = round(a / math.tau)
        error = math.hypot(a - row["winding"] * math.tau, w)
        if row["best_error"] is None or error < row["best_error"]:
            row["best_error"] = error
        witness = dict(
            actions=u.tolist(),
            winding=k,
            peak=peak,
            terminal=x[-1].tolist(),
            max_speed=float(np.max(abs(x[:, 1]))),
            fixed_error=math.hypot(a, w),
            wrapped_error=_wrapped(a, w),
            refined_error=None,
            refined_max_speed=None,
        )
        verified = self.out["witnesses"]
        if error <= self.tol:
            if row["equality"] == "excluded":
                self.out.setdefault("contradictions", []).append(
                    dict(event="equality", winding=row["winding"], witness=witness)
                )
            row["equality"] = "witness"
            if row["winding"] == 0:
                verified.setdefault("equality", witness)
                if interior:
                    self.out["interior"] = True
                    if 1 < self.n <= 32:
                        self.work["derivative_steps"] += self.n
                        self.out["tangent"] = _tangent(x, u, self.cap)
                        self.out["tangent_consistent"] = self.out["tangent"]["all_velocities"]
            else:
                # This branch can never supply an intended-winding equality.
                row["alternate_witness"] = witness
        if self.equality_only:
            return error
        if error <= self.eta:
            if row["tolerance"] == "excluded":
                self.out.setdefault("contradictions", []).append(
                    dict(event="tolerance", winding=row["winding"], witness=witness)
                )
            row["tolerance"] = "witness"
        if witness["wrapped_error"] <= self.eta:
            verified.setdefault("tolerance", witness)
            if "full" not in verified:
                try:
                    self.work["refined_replays"] += 1
                    refined = plant.refined(self.q, u[:, None])
                    witness["refined_error"] = _wrapped(*_scaled(refined[-1] - self.target))
                    witness["refined_max_speed"] = float(np.max(abs(refined[:, 1])))
                    max_speed = max(witness["max_speed"], witness["refined_max_speed"])
                    if max_speed <= self.envelope and witness["refined_error"] <= self.eta:
                        verified["full"] = witness
                except (FloatingPointError, ArithmeticError, ValueError) as exc:
                    row["refined_failure"] = str(exc)
        return error

    def finish(self):
        out = self.out
        witnesses = out["witnesses"]
        branches = out["branches"]
        out["equality"] = branches[0]["equality"]
        if all(r["tolerance"] == "excluded" for r in branches) and "failure" not in out:
            out["tolerance"] = "excluded"
        if abs(self.q[1]) > self.envelope:
            out["full"] = "excluded"
            out["envelope_exclusion"] = "initial_speed"
        elif abs(self.target[1]) > self.envelope + self.eta * SQ + 1e-10:
            out["full"] = "excluded"
            out["envelope_exclusion"] = "terminal_speed"
        elif out["tolerance"] == "excluded":
            out["full"] = "excluded"
        for event in witnesses:
            if out[event] == "excluded":
                out.setdefault("contradictions", []).append(event)
            out[event] = "witness"
        selected = next((witnesses[k] for k in reversed(EVENTS) if k in witnesses), None)
        if selected is not None:
            out["winding"] = selected["winding"]
            out["witness_peak"] = selected["peak"]
            out["witness_max_speed"] = selected["max_speed"]
            out["witness_refined_max_speed"] = selected["refined_max_speed"]
        out["borderline"] = any(out[k] == "unresolved" for k in ("equality", "tolerance")) or any(
            r.get("borderline", False) for r in branches
        )
        return out


def _singleton(ctx):
    """At C=0 the single sequence is the entire box, for every horizon."""
    row = ctx.branch(0)
    ctx.replay([0.0] * ctx.n, row)
    x = ctx.q
    for _ in range(ctx.n):
        x = plant.exact_step(x, [0.0])
    ctx.work["replays"] += 1
    a, w = _scaled(x - ctx.target)
    err = allowance(ctx.q, 0.0, ctx.n)
    row["roundoff_pad"] = err
    if math.hypot(a, w) > ctx.tol + err:
        row["equality"] = "excluded"
    if _wrapped(a, w) > ctx.eta + err:
        row["tolerance"] = "excluded"
    elif "tolerance" in ctx.out["witnesses"]:
        row["tolerance"] = "witness"


def _one(ctx):
    """Original Lipschitz grid with an explicit cap, plus fixed-angle inversion."""
    row = ctx.branch(0)
    u = np.linspace(-ctx.cap, ctx.cap, 6001)
    y = plant.exact_step(ctx.q, u[:, None])
    ctx.work["grid_actions"] = len(u)
    da, dw = ((y - ctx.target) / plant.STATE_SCALE).T
    wrapped = np.hypot(np.arctan2(np.sin(da), np.cos(da)), dw)
    lip = plant.DT * math.exp(SQ * plant.DT) / SQ
    pad = 1e-10 + 64 * np.finfo(float).eps * max(map(abs, (*ctx.q, *ctx.target)))
    grid_pad = float(lip * max(np.diff(u)) / 2 + pad)
    j = int(wrapped.argmin())
    lower = max(0.0, float(wrapped[j]) - grid_pad)
    ctx.out.update(
        one_step_lipschitz=lip,
        one_step_min_error=float(wrapped[j]),
        one_step_best_action=float(u[j]),
        one_step_lower_bound=lower,
    )
    ctx.replay([u[j]], row)
    ctx.out["one_step_status"] = (
        "witness"
        if "full" in ctx.out["witnesses"]
        else "infeasible"
        if lower > ctx.eta
        else "unresolved"
    )
    if lower > ctx.eta:
        row["tolerance"] = "excluded"
    k = int(np.hypot(da, dw).argmin())
    if math.hypot(da[k], dw[k]) > grid_pad + ctx.tol:
        row["equality"] = "excluded"
        # A non-grid exact hit on a *different* winding can still be a
        # physical witness. Keep the original grid statistic separate.
        if not ctx.equality_only and lower <= ctx.eta and "full" not in ctx.out["witnesses"]:
            strip = Strip(ctx.q, 1, ctx.cap)
            ctx.work["forward"] = strip.work
            for winding in _representatives(strip, None, ctx):
                if winding:
                    branch = ctx.branch(winding)
                    edge = strip.edge(0, ctx.target[0] + winding * math.tau)
                    branch["angle"] = edge.summary()
                    ctx.replay(strip.controls(0, edge.t), branch)
        return
    strip = Strip(ctx.q, 1, ctx.cap)
    edge = strip.edge(0, ctx.target[0])
    row["angle"] = edge.summary()
    ctx.replay(strip.controls(0, edge.t), row)
    ctx.work["forward"] = strip.work
    if row["equality"] == "witness":
        return
    # At exactly the requested angle there is at most one action. Include
    # the numerical equality radius also in the angular speed enclosure.
    interval = strip.enclosure(ctx.target[0] - ctx.tol, ctx.target[0] + ctx.tol)
    w = ctx.target[1] / SQ
    if interval is None or w < interval[0] - ctx.tol or w > interval[1] + ctx.tol:
        row["equality"] = "excluded"


def _boundary(ctx, strip, target, row, center_excluded):
    """Lower bound on both continuous boundaries by a Lipschitz priority queue.

    A distance lower bound on the boundary excludes a ball only when the
    center itself is known to be outside the strip.
    """
    bounds = []
    best = (math.inf, 0, 0)

    def test(side, t):
        nonlocal best
        value = math.dist(strip.curve(side, t), target)
        best = min(best, (value, side, t))
        return value

    def enqueue(side, a, b, da, db):
        # Both endpoints bound the whole interval. Combining the two cones
        # gives at least half the sum of endpoint distances minus L*width.
        angular = max(
            0.0,
            strip.curve(side, a)[0] - target[0],
            target[0] - strip.curve(side, b)[0],
        )
        lower = max(angular, (da + db - strip.lipschitz * (b - a)) / 2)
        heapq.heappush(bounds, (max(0.0, lower - strip.pad), side, a, b, da, db))

    for side in (0, 1):
        distances = [test(side, t) for t in range(strip.n + 1)]
        for j in range(strip.n):
            enqueue(side, j, j + 1, distances[j], distances[j + 1])
    for side in (0, 1):
        test(side, strip.edge(side, target[0]).t)
    radii = [ctx.tol] if ctx.equality_only else [ctx.tol, ctx.eta]
    subdivisions = 0
    while any(bounds[0][0] <= r < best[0] + strip.pad for r in radii):
        if subdivisions >= ctx.budget:
            ctx.out["budget_limited"] = True
            break
        lb, side, a, b, da, db = heapq.heappop(bounds)
        c = (a + b) / 2
        if c in (a, b):
            heapq.heappush(bounds, (lb, side, a, b, da, db))
            row["borderline"] = True
            break
        dc = test(side, c)
        enqueue(side, a, c, da, dc)
        enqueue(side, c, b, dc, db)
        subdivisions += 1
    ctx.work["subdivisions"] += subdivisions
    lower = bounds[0][0]
    upper, side, t = best
    row["boundary"] = dict(
        lower=lower,
        upper=upper + strip.pad,
        side=side,
        t=t,
        subdivisions=subdivisions,
        closest_open_interval=list(bounds[0][1:4]),
        center_excluded=center_excluded,
    )
    if upper <= max(radii) + strip.pad:
        ctx.replay(strip.controls(side, t), row)
    if center_excluded:
        for event, radius in zip(("equality", "tolerance"), radii, strict=False):
            if lower > radius:
                row[event] = "excluded"


def _single_search(ctx, strip, row):
    t = _scaled(ctx.target)
    a, w = target = (t[0] + math.tau * row["winding"], t[1])
    left, right = strip.domain
    outside = max(left - a, a - right)
    if outside > strip.pad + max(ctx.tol, ctx.eta):
        row.update(equality="excluded", tolerance="excluded", reason="angle_domain")
        return
    center_excluded = outside > strip.pad
    if not center_excluded:
        lo, hi = strip.section(a)
        row["center"] = [lo.summary(), hi.summary()]
        center_excluded = w < lo.speed - lo.error or w > hi.speed + hi.error
        if not center_excluded:
            strict = outside < -strip.pad and lo.speed + lo.error < w < hi.speed - hi.error
            angle = min(right, max(left, a))
            actions, root = strip.realize(angle, w)
            row["interpolation"] = root
            ctx.replay(actions, row, interior=strict)
            row["borderline"] = not strict
            if row["equality"] == "witness" and (
                ctx.equality_only or row["tolerance"] == "witness"
            ):
                return
    _boundary(ctx, strip, target, row, center_excluded)


def _clip_angle(strip, angle):
    return min(strip.domain[1], max(strip.domain[0], angle))


def _intersection(ctx, forward, backward, row, event, radius):
    """Cover the entire possible meeting domain or find a replay witness.

    For radius>0 the backward strip expands in *both* scaled coordinates.
    Even in the equality arm expand by the numerical witness tolerance. This
    makes exclusion conservative at the comparison threshold.
    """
    shift = math.tau * row["winding"]
    padding = INVERSE ** (2 * backward.n) * radius
    fa, fb = forward.domain
    ba, bb = backward.domain
    flo, fhi = fa - forward.pad, fb + forward.pad
    blo, bhi = ba - backward.pad, bb + backward.pad
    # Guard the translation in both directions. The intersection and its
    # inverse translation can round differently at a common endpoint.
    guard = rounding_guard(flo, fhi, blo, bhi, shift, padding)
    lo = max(flo, blo + shift - padding - guard)
    hi = min(fhi, bhi + shift + padding + guard)
    info = row[event + "_search"] = dict(
        padding=padding,
        translation_guard=guard,
        interval=[lo, hi],
        splits=0,
        discarded=0,
        max_sampled_gap=None,
    )
    if lo > hi:
        row[event] = "excluded"
        info["reason"] = "angle_domain"
        return
    heap = []
    best = None

    def enqueue(a, b):
        # G upper bound using *all* backward angles within padding of I.
        # If either strip has no point there, the whole interval is disjoint.
        f = forward.enclosure(a, b)
        # Let the strip enclose its own domain. A second clipping operation
        # could lose a touching interval before the strip applies its padding.
        r = backward.enclosure(a - shift - padding - guard, b - shift + padding + guard)
        if f is None or r is None:
            info["discarded"] += 1
            return
        gap = min(f[1], r[1] + padding) - max(f[0], r[0] - padding)
        gap += rounding_guard(*f, *r, padding)
        if gap < 0:
            info["discarded"] += 1
        else:
            heapq.heappush(heap, (-gap, a, b))

    def try_meeting(a):
        nonlocal best
        x, y = _clip_angle(forward, a), _clip_angle(backward, a - shift)
        fl, fh = forward.section(x)
        bl, bh = backward.section(y)
        lower, upper = max(fl.speed, bl.speed), min(fh.speed, bh.speed)
        gap = upper - lower
        dx = abs(x - shift - y)
        distance = math.hypot(dx, max(0.0, -gap))
        if best is None or distance < best[0]:
            best = (distance, x, y, fl, fh, bl, bh)
        if info["max_sampled_gap"] is None or gap > info["max_sampled_gap"]:
            info.update(max_sampled_gap=gap, angle=x, inverse_angle=y)
        if dx <= forward.pad + backward.pad and gap >= 0:
            # Positive raw overlap alone is insufficient. Verify the repaired
            # halves together, even if a midpoint happens to be on a boundary.
            strict = (
                max(fl.speed + fl.error, bl.speed + bl.error)
                < min(fh.speed - fh.error, bh.speed - bh.error)
                and fa + forward.pad < x < fb - forward.pad
                and ba + backward.pad < y < bb - backward.pad
            )
            realize((distance, x, y, fl, fh, bl, bh), strict)
            if row[event] == "witness":
                info["reason"] = "verified_overlap"
                return True
            row["borderline"] = True
        return False

    def realize(meeting, strict):
        _, x, y, fl, fh, bl, bh = meeting
        mid = (max(fl.speed, bl.speed) + min(fh.speed, bh.speed)) / 2
        f, fs = forward.realize(x, mid)
        b, bs = backward.realize(y, mid)
        info["meeting"] = dict(
            angle=x,
            inverse_angle=y,
            scaled_speed=mid,
            strict=strict,
            forward=[fl.summary(), fh.summary()],
            backward=[bl.summary(), bh.summary()],
            interpolation=[fs, bs],
        )
        ctx.replay(f + b, row, interior=strict)

    # Prefer the center of the unpadded common domain when possible.
    a0, a1 = max(fa, ba + shift), min(fb, bb + shift)
    if a0 <= a1:
        if try_meeting((a0 + a1) / 2):
            return
        # An independently checkable short-split case is B=2. Both
        # one-command strips have zero width. A crossing of their signed
        # central speed gap then needs a root, not a sampled positive gap.
        if forward.n == 1 and a0 < a1 and ctx.budget:

            def signed(a):
                return forward.edge(0, a).speed - backward.edge(0, a - shift).speed

            v0, v1 = signed(a0), signed(a1)
            if v0 * v1 <= 0:
                sign = 1 if v0 < v1 else -1
                root, bracket = _root(
                    lambda z: sign * signed(z), 0.0, a0, a1, sign * v0, sign * v1, 2e-12
                )
                info["crossing_bracket"] = bracket
                if try_meeting(root):
                    return
                realize(best, False)
                if row[event] == "witness":
                    info["reason"] = "verified_curve_crossing"
                    return
    enqueue(lo, hi)
    while heap:
        if info["splits"] >= ctx.budget:
            info["reason"] = "budget"
            ctx.out["budget_limited"] = True
            break
        _, a, b = heap[0]
        c = (a + b) / 2
        if c in (a, b) or b - a <= forward.pad + backward.pad:
            info["reason"] = "borderline"
            row["borderline"] = True
            break
        if try_meeting(c):
            return
        if best[0] <= padding:
            # The enlarged strips already meet at a sampled pair. Further
            # subdivision with this same global padding cannot disprove it.
            # Attempt a real concatenation below. A miss remains unresolved.
            info["reason"] = "padded_overlap"
            break
        heapq.heappop(heap)
        info["splits"] += 1
        ctx.work["subdivisions"] += 1
        enqueue(a, c)
        enqueue(c, b)

    if not heap:
        row[event] = "excluded"
        info["reason"] = "separated"
        return
    info["open_intervals"] = len(heap)
    info["max_gap_upper"] = -heap[0][0]
    info["widest_gap_interval"] = list(heap[0][1:])
    if best is not None:
        realize(best, False)
        if row[event] == "witness":
            info["reason"] = "verified_approximation"


def _representatives(forward, backward, ctx):
    """Winding numbers retained by angular domain overlap, plus winding zero."""
    lo, hi = forward.domain
    pad = max(ctx.eta, ctx.tol)
    if backward is None:
        a = b = ctx.target[0]
    else:
        a, b = backward.domain
        pad = pad * INVERSE ** (2 * backward.n) + backward.pad
    pad += forward.pad + 64 * math.ulp(1.0) * (1 + abs(a) + abs(b) + abs(lo) + abs(hi))
    k0 = math.ceil((lo - b - pad) / math.tau)
    k1 = math.floor((hi - a + pad) / math.tau)
    if k1 - k0 > 10000:
        raise Indeterminate("angular representative range too large")
    yield 0
    if not ctx.equality_only:
        for k in range(k0, k1 + 1):
            if k:
                yield k


def _search(ctx, split):
    if ctx.cap == 0:
        ctx.out["criterion"] = "singleton"
        _singleton(ctx)
        return
    if ctx.n == 1:
        ctx.out["criterion"] = "lipschitz_grid"
        _one(ctx)
        return
    n = ctx.n // 2 if split else ctx.n
    ctx.out["criterion"] = "split_intersection" if split else "ordered_strip"
    forward = Strip(ctx.q, n, ctx.cap)
    ctx.out.update(
        angle_domain=list(forward.domain),
        forward_pad=forward.pad,
        fill_lipschitz=forward.lipschitz,
    )
    ctx.work["forward"] = forward.work
    backward = None
    if split:
        before = backward_strip.cache_info().hits
        backward = backward_strip(ctx.target, n, ctx.cap)
        hit = backward_strip.cache_info().hits > before
        # Cache keys and knots are tied to the exact physical target. Bound
        # transient storage for angle probes when many starts share that target.
        if len(backward.curve_points) > 16000:
            backward.curve_points = {
                (s, i): backward.curve(s, i) for s in (0, 1) for i in range(n + 1)
            }
            backward.edges.clear()
        ctx.out.update(
            inverse_domain=list(backward.domain),
            inverse_pad=backward.pad,
            inverse_lipschitz=INVERSE ** (2 * n),
        )
        baseline = backward.work.copy() if hit else dict.fromkeys(backward.work, 0)
        ctx.work["inverse_cache_hit"] = hit
    try:
        for k in _representatives(forward, backward, ctx):
            row = ctx.branch(k)
            if not split:
                _single_search(ctx, forward, row)
                continue
            _intersection(ctx, forward, backward, row, "equality", ctx.tol)
            if ctx.equality_only or row["tolerance"] == "witness":
                continue
            if ctx.eta <= ctx.tol and row["equality"] == "excluded":
                row["tolerance"] = "excluded"
                continue
            _intersection(ctx, forward, backward, row, "tolerance", ctx.eta)
    finally:
        if split:
            ctx.work["inverse"] = {
                name: (v - baseline[name] if name != "max_inverse_residual" else v)
                for name, v in backward.work.items()
            }


def _run(q, target, n, cap, eta, envelope, budget, equality_tol, split, equality_only=False):
    started = perf_counter()
    q, target = _validate(q, target, n, cap, eta, envelope, budget, equality_tol)
    ctx = _Audit(
        q,
        target,
        int(n),
        float(cap),
        float(eta),
        float(envelope),
        float(equality_tol),
        budget,
        equality_only,
    )
    if n not in HORIZONS or (split and n % 2) or not supported():
        ctx.out.update(dict.fromkeys(EVENTS, "unsupported"))
        ctx.out["failure"] = "unsupported map or horizon"
    else:
        try:
            _search(ctx, n == 64 or split)
        except (Indeterminate, FloatingPointError, OverflowError) as exc:
            ctx.out["failure"] = str(exc)
            if not ctx.out["branches"]:
                ctx.branch(0)
        ctx.finish()
    ctx.out["seconds"] = perf_counter() - started
    return ctx.out


def audit(q, target, B, cap, eta, envelope, *, budget=256, equality_tol=1e-8, split=False):
    """Classify fixed equality, wrapped tolerance and full dual replay separately.

    budget counts subdivisions per winding and search. B=64 always uses the
    split search. split=True also enables its independent short-horizon check.
    """
    return _run(q, target, B, cap, eta, envelope, budget, equality_tol, split)


def _bisect_capacity(probe, maximum, iterations):
    """Never move an endpoint of a bracket on an inconclusive trial."""
    low, high = 0.0, float(maximum)
    at_zero = probe(low)
    if at_zero == "witness":
        return 0.0, 0.0, "zero"
    if at_zero == "unsupported":
        return None, None, "unsupported"
    at_upper = probe(high)
    if at_upper == "excluded":
        return high, None, "above_range"
    if at_upper != "witness" or at_zero != "excluded":
        return (
            low if at_zero == "excluded" else None,
            high if at_upper == "witness" else None,
            "unresolved",
        )
    for _ in range(iterations):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        status = probe(mid)
        if status == "witness":
            high = mid
        elif status == "excluded":
            low = mid
        else:
            return low, high, "unresolved"
    return low, high, "bracketed"


def margin(q, target, B, *, maximum=8.0, iterations=10, budget=256, equality_tol=1e-8):
    """Minimum peak estimate for fixed-winding equality, independent of speed."""
    if type(iterations) is not int or iterations < 0 or maximum <= 0 or not math.isfinite(maximum):
        raise ValueError("Invalid torque search range or iteration count")
    started = perf_counter()
    trials = []

    def probe(cap):
        result = _run(q, target, B, cap, 0.0, 1.0, budget, equality_tol, False, True)
        trials.append(
            dict(
                cap=cap,
                status=result["equality"],
                witness=result["witnesses"].get("equality"),
                branches=result["branches"],
                budget_limited=result["budget_limited"],
                work=result["work"],
                failure=result.get("failure"),
                seconds=result["seconds"],
            )
        )
        return result["equality"]

    low, high, status = _bisect_capacity(probe, maximum, iterations)
    return dict(
        status=status,
        lower=low,
        upper=high,
        trials=trials,
        seconds=perf_counter() - started,
        equality_tol=equality_tol,
        maximum=maximum,
        iterations=iterations,
        evidence="numerical",
    )


def strip_data(q, target, B, cap, *, samples=129):
    """Physical curves for saved figures. Never used as a decision mesh."""
    q, target = _validate(q, target, B, cap, 0.0, 1.0, 0, 1e-8)
    if B not in HORIZONS or samples < 2 or not supported():
        raise ValueError("Unsupported strip diagram settings")
    n = B // 2 if B == 64 else B
    out = dict(
        query=list(q),
        target=list(target),
        forward_L=None,
        forward_R=None,
        backward_L=None,
        backward_R=None,
        commands=n,
        cap=float(cap),
        B=int(B),
    )
    for reverse, key in [(False, "forward"), (True, "backward")]:
        if reverse and B != 64:
            continue
        # Include every integer knot even with a coarse rendering resolution.
        strip = Strip(target if reverse else q, n, cap or 1.0, backward=reverse)
        ts = sorted(set(range(n + 1)).union(np.linspace(0, n, samples).tolist()))
        for side, label in enumerate(("L", "R")):
            if cap == 0:
                points = [strip.evaluate([0.0] * n)]
            else:
                points = [strip.curve(side, t) for t in ts]
            out[key + "_" + label] = (plant.STATE_SCALE * points).tolist()
    return out
