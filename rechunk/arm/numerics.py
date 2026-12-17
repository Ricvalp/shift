"""Float64 branch solves and a cancellation-resistant excess estimator."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import mechanics as plant

EPS = np.finfo(np.float64).eps


class Unresolved(ArithmeticError):
    """Do not average over an incomplete discrete measure."""


@lru_cache(maxsize=8)
def quadrature(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return tuple(zip((nodes + 1) / 2, weights / 2))


def integrate(rhs, r, settings, log):
    from scipy.integrate import solve_ivp

    sol = solve_ivp(
        rhs, (0.0, 1.0), r, method="DOP853", rtol=settings["rtol"], atol=settings["atol"]
    )
    log.append(
        dict(
            success=sol.success,
            message=sol.message,
            end=sol.t[-1],
            nfev=sol.nfev,
            times=sol.t,
            final=sol.y[:, -1],
        )
    )
    if not sol.success or sol.t[-1] != 1.0 or not np.isfinite(sol.y).all():
        raise Unresolved(f"DOP853 failed at {sol.t[-1]}: {sol.message}")
    return sol.y[:, -1]


def lift(theta, x, waypoint, settings, log):
    r = np.zeros(2)
    for start, end in [(np.zeros_like(x), waypoint), (waypoint, x)]:
        dx = end - start
        if not np.any(dx):
            continue

        def rhs(t, coord, start=start, dx=dx):
            return plant.horizontal(theta, start + t * dx, coord, dx)

        r = integrate(rhs, r, settings, log)
    return r


def objective(theta, h, r, source):
    """Value, gradient and true Hessian of the full squared norm in r."""
    residual = plant.embed(theta, h, r) - source
    jac, hess = plant.fiber_derivatives(theta, h, r)
    return (
        residual @ residual,
        2 * (jac.T @ residual),
        2 * (jac.T @ jac + np.einsum("i,ijk->jk", residual, hess)),
    )


def _armijo(r, delta, grad, residual, trial, scale, hessian, order):
    """Test sufficient decrease at the actual floating-point displacement.

    Subtracting residuals avoids one cancellation, but rounding each residual
    before subtraction can still reverse the sign. Near the Armijo boundary
    integrate the true curvature, including the nonstationary linear term.
    """
    linear = grad @ delta
    required = 1e-4 * linear
    raw = (trial - residual) @ (trial + residual)
    # This scale selects the evaluator. It never relaxes sufficient decrease.
    resolution = 32 * EPS * max(scale**2, residual @ residual, trial @ trial)
    ambiguous = abs(raw - required) <= resolution
    change = linear + integral(hessian, r, delta, order) if ambiguous else raw
    return {
        "raw_change": raw,
        "resolution": resolution,
        "integrated": bool(ambiguous),
        "change": change,
        "required": required,
        "accepted": bool(linear < 0 and change <= required),
    }


def project(theta, h, source, initial, settings, cfg, log):
    """Newton on a local fiber. Stop in coordinate units at the float64 scale.

    The first step is always attempted unless the gradient is exactly zero.
    A small objective or gradient in absolute units is *never* a stop criterion.
    Resolve tiny objective changes by Taylor integration. At coordinate
    roundoff attempt undamped Newton and retain the iterate with smallest
    estimated coordinate correction.
    """

    def along(s):
        return objective(theta, h, s, source)[2]

    r = initial.copy()
    scale = max(np.linalg.norm(h), np.linalg.norm(initial), np.linalg.norm(source))
    tol = settings["newton_ulps"] * EPS * scale
    best, previous = None, []
    log["iterations"] = trace = []
    log["termination"] = "iteration_limit"
    for iteration in range(cfg["newton_max"]):
        cost, grad, hess = objective(theta, h, r, source)
        eigen_min, eigen_max = np.linalg.eigvalsh(hess)
        entry = dict(gradient=grad, cost=cost, min_eig=eigen_min, r=r)
        trace.append(entry)
        # Stabilization affects only search directions, never the final Hessian.
        shift = max(0.0, 1e-8 * max(1.0, eigen_max) - eigen_min)
        step = -np.linalg.solve(hess + shift * np.eye(2), grad)
        norm = np.linalg.norm(step)
        entry.update(step=step, shift=shift)
        if shift == 0 and (best is None or norm < best[0]):
            best = (norm, r, grad, hess, eigen_min)
        if shift == 0 and (norm == 0 or (iteration and norm <= tol)):
            log["termination"] = "exact" if norm == 0 else "coordinate_tolerance"
            break
        if shift == 0 and norm <= 128 * EPS * scale:
            if any(np.array_equal(r + step, old) for old in previous):
                log["termination"] = "roundoff_cycle"
                break
            previous.append(r)
            entry["alpha"] = 1.0
            r = r + step
            continue
        residual = plant.embed(theta, h, r) - source
        entry["line_search"] = []
        for backtrack in range(cfg["backtracks"]):
            alpha = 2.0 ** (-backtrack)
            candidate = r + alpha * step
            trial = plant.embed(theta, h, candidate) - source
            check = _armijo(
                r, candidate - r, grad, residual, trial, scale, along, settings["order"]
            )
            entry["line_search"].append({"alpha": alpha, **check})
            if check["accepted"]:
                r = candidate
                entry["alpha"] = alpha
                break
        else:
            log["termination"] = "backtrack_limit"
            raise Unresolved("Newton backtracking exhausted")
    if best is None:
        raise Unresolved("No positive-definite local Hessian")
    norm, r, grad, hess, eigen_min = best
    log.update(
        gradient=grad,
        step_norm=norm,
        min_eig=eigen_min,
        count=len(trace),
        tolerance=tol,
        at_roundoff=bool(norm > tol),
    )
    if eigen_min <= 0 or not np.isfinite(norm) or norm > max(tol, 128 * EPS * scale):
        raise Unresolved("Newton correction exceeds coordinate precision")
    return r, grad, hess


def integral(hessian, optimum, delta, order):
    """Exact Taylor remainder up to quadrature, without a stationarity term."""
    return sum(
        weight * (1 - t) * (delta @ hessian(optimum + t * delta) @ delta)
        for t, weight in quadrature(order)
    )


def excess(theta, h, source, assigned, optimum, grad, hess, settings, cfg, compare):
    delta = assigned - optimum

    def along(s):
        return objective(theta, h, s, source)[2]

    def distance_squared(r):
        vec = plant.embed(theta, h, r) - source
        return vec @ vec

    raw, fresh = distance_squared(assigned), distance_squared(optimum)
    naive, linear = raw - fresh, grad @ delta
    error_est = 0.5 * (grad @ np.linalg.solve(hess, grad))
    if np.array_equal(assigned, optimum):
        value = 0.0
    else:
        value = integral(along, optimum, delta, settings["order"])
    higher = None
    if compare:
        higher = integral(along, optimum, delta, cfg["tighter"]["order"])
    # The gradient residual and local quadratic energy to the stationary point
    # estimate roundoff at scales *below* the resolution of a directed pair.
    # Such values remain in the exact mean. Keep their contribution visible.
    scale = max(np.linalg.norm(h), np.linalg.norm(assigned), np.linalg.norm(source))
    floor = (128 * EPS * scale) ** 2 * np.linalg.eigvalsh(hess)[-1]
    uncertainty = abs(linear) + error_est
    reason = ""
    if not np.isfinite([value, naive, linear, error_est]).all() or value < 0:
        reason = "invalid_excess"
    elif value == 0 and error_est == 0:
        reason = "exact_zero"
    elif value <= floor and uncertainty <= 4 * floor:
        reason = "resolution_floor"
    elif uncertainty > cfg["pair_linear_rtol"] * value:
        reason = "stationarity"
    elif higher is not None and abs(higher - value) > cfg["quadrature_rtol"] * value:
        reason = "quadrature"
    naive_resolved = bool(abs(value) > 1e6 * EPS * (raw + fresh))
    naive_error = naive - (value + linear)
    if naive_resolved and abs(naive_error) > 1e-7 * abs(value) + 128 * EPS * (raw + fresh):
        reason = "subtraction"
    return dict(
        excess=value,
        linear_term=linear,
        stationarity_energy=error_est,
        linear_ratio=abs(linear) / value if value > 0 else None,
        naive=naive,
        naive_resolved=naive_resolved,
        naive_error=naive_error,
        higher=higher,
        status=reason or "resolved",
        delta=delta,
        raw_reduced=raw,
        fresh_reduced=fresh,
    )
