"""Constrained rollout optimization with a box-aware first-order certificate."""

import numpy as np
from scipy.optimize import lsq_linear, minimize

from .linear import Failure, checked, inf


def stationarity(g, D, x, bounds, active_tol):
    """Minimum KKT residual over free equality and nonnegative box multipliers."""
    n = len(g)
    normals = [D.T]
    if bounds is not None:
        lower, upper = bounds
        normals += [-np.eye(n)[:, x - lower <= active_tol], np.eye(n)[:, upper - x <= active_tol]]
    mat = np.column_stack(normals)
    count = mat.shape[1] - len(D)
    if count == 0:
        multipliers = np.linalg.lstsq(mat, -g, rcond=None)[0]
    else:
        lb = np.zeros(mat.shape[1])
        lb[: len(D)] = -np.inf
        fit = lsq_linear(mat, -g, bounds=(lb, np.inf), method="bvls", tol=1e-12)
        if not fit.success:
            raise Failure("stationarity", detail=str(fit.message))
        multipliers = fit.x
    return inf(g + mat @ multipliers), int(count)


def direct(sys):
    opt = sys.options
    h = sys.ad.prefix(1.0)
    x0 = sys.expert[:-1].ravel().copy()
    old_x = old_terms = None

    def evaluate(x):
        nonlocal old_x, old_terms
        if old_x is None or not np.array_equal(x, old_x):
            z = sys.ad.linearize(h, sys.action(x))
            residual = z.psi - sys.anchor
            grad = checked(z.J[:, : -sys.a].T @ residual)
            objective = checked(0.5 * (residual @ residual))
            old_terms = z, objective, grad
            old_x = x.copy()
        return old_terms

    def fun(x):
        _, cost, grad = evaluate(x)
        return cost, grad

    z0 = evaluate(x0)[0]
    selected = sys.free_rows[sys.factor(z0).rows()]
    sys.log["optimizer_rows"] = selected
    sys.log["optimizer_trace"] = []

    def constraints(x):
        return evaluate(x)[0].end[selected] - sys.target[selected]

    def jac(x):
        return evaluate(x)[0].D[selected, : -sys.a]

    def accepted(x):
        z, cost, _ = evaluate(x)
        sys.factor(z)
        sys.log["optimizer_trace"].append(
            dict(
                cost=float(cost),
                endpoint=inf(z.end - sys.target),
                rank=sys.log["rank"],
                spectrum=sys.log["spectrum"],
            )
        )

    bounds = None if sys.bounds is None else tuple(side[:-1].ravel() for side in sys.bounds)
    result = minimize(
        fun,
        x0,
        method="SLSQP",
        jac=True,
        constraints=[dict(type="eq", fun=constraints, jac=jac)] if len(selected) else [],
        bounds=None if bounds is None else list(zip(*bounds)),
        options=dict(ftol=opt.direct_ftol, maxiter=opt.direct_maxiter),
        callback=accepted,
    )
    sys.log.update(
        optimizer_status=int(result.status),
        optimizer_message=str(result.message),
        optimizer_success=bool(result.success),
        iterations=int(result.nit),
        objective_evaluations=int(result.nfev),
    )
    z, _, gradient = evaluate(result.x)
    factor = sys.factor(z)
    # Certify against independent rows of the actual final Jacobian.
    residual, count = stationarity(
        gradient, factor.D[factor.rows()], result.x, bounds, opt.active_tol
    )
    sys.log.update(
        stationarity=residual,
        active_bounds=count,
        stationarity_scaled=residual / max(1.0, inf(gradient)),
    )
    u = sys.action(result.x)
    failures = []
    if not result.success:
        failures.append("optimization")
    if sys.log["stationarity_scaled"] > opt.stationarity_tol:
        failures.append("stationarity")
    try:
        sys.validate(1.0, u)
    except Failure as exc:
        failures.append(exc.reason)
        sys.log["validation_failure"] = exc.details
    if failures:
        raise Failure(failures[0], reasons=failures)
    return u
