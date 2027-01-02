"""Dense equality-constrained box QPs with a post-solve KKT certificate."""

from math import isfinite

import numpy as np
from scipy.optimize import linprog, lsq_linear, minimize

from .linear import Factor, Failure, checked, inf


def failure_detail(err):
    """Keep diagnostics JSON-safe when a singular solve overflowed."""

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if hasattr(value, "tolist"):
            return clean(value.tolist())
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not isfinite(value):
            return None
        return value

    return clean(getattr(err, "details", str(err)))


def factor(G, J, opt):
    return Factor(
        G, J, rank_rtol=opt.rank_rtol, rank_margin=opt.rank_margin, max_condition=opt.max_condition
    )


def dual_check(g, J, x, lo, hi, tol):
    """Post-check KKT with free equality and nonnegative box multipliers."""
    low = np.flatnonzero(x - lo <= tol)
    high = np.flatnonzero(hi - x <= tol)
    ident = np.eye(len(x))
    mat = np.c_[J.T, -ident[:, low], ident[:, high]]
    m = len(J)
    if len(low) + len(high):
        lb = np.zeros(mat.shape[1])
        lb[:m] = -np.inf
        fit = lsq_linear(mat, -g, bounds=(lb, np.inf), method="bvls", tol=1e-13)
        if not fit.success:
            raise Failure("dual", message=str(fit.message))
        coeff = checked(fit.x)
    else:
        coeff = checked(np.linalg.lstsq(mat, -g, rcond=None)[0])
    slack = np.r_[x[low] - lo[low], hi[high] - x[high]]
    return dict(
        stationarity=inf(g + mat @ coeff) / max(inf(g), 1.0),
        complementarity=inf(coeff[m:] * slack),
        dual_violation=inf(np.minimum(coeff[m:], 0)),
        equality_dual=coeff[:m].tolist(),
        lower=low.tolist(),
        upper=high.tolist(),
        bound_dual=coeff[m:].tolist(),
    )


def _solve_face(G, g, J, b, x, lo, hi, low, high, opt, tol):
    y = x.copy()
    y[low], y[high] = lo[low], hi[high]
    free = ~(low | high)
    if free.any():
        # Conditional minimum from a checked reduced weighted solve.
        fac = factor(G[free][:, free], J[:, free], opt)
        sol = fac.solve(b - J @ (y - x), (G @ (y - x) + g)[free], compatibility_tol=tol)
        y[free] += sol.velocity
    return checked(y)


def box_qp(G, g, J, b, x, lo, hi, opt):
    """Minimize 1/2 d'Gd+g'd with Jd=b and lo<=x+d<=hi, returning x+d.

    A bound optimizer identifies a candidate face. Re-solve on that face,
    validate all endpoint rows and nonnegative multipliers. Each new QP is
    free to release any previous constraint. Never clip a returned optimizer.
    """
    if np.any(lo > hi):
        raise Failure("empty_box")
    fac = factor(G, J, opt)
    tol = min(1e-10, opt.compatibility_tol, opt.stationarity_tol)
    free = fac.solve(b, g, compatibility_tol=tol)
    y = x + free.velocity
    msg = "unconstrained"
    steps = 0

    def certify(y):
        if np.any(y < lo) or np.any(y > hi):
            raise Failure("qp_box")
        metrics = dual_check(G @ (y - x) + g, J, y, lo, hi, tol)
        err = inf(J @ (y - x) - b)
        metrics.update(equality=err, status=msg, iterations=steps)
        if (
            err > tol * max(1.0, inf(b))
            or max(metrics[k] for k in ("stationarity", "complementarity", "dual_violation"))
            > 5 * tol
        ):
            raise Failure("qp_kkt", **metrics)
        return y, metrics

    if np.all(y >= lo) and np.all(y <= hi):
        return certify(y)
    rows = fac.rows()
    # Scale the objective so that a small step still identifies the active face.
    initial = np.maximum(lo, np.minimum(x, hi))
    scale = max(inf(g), inf(G @ free.velocity), inf(G @ (initial - x)), 1e-10)
    norm = np.maximum(1e-14, np.linalg.norm(J[rows], axis=1))
    D = J[rows] / norm[:, None]

    def objective(z):
        d = z - x
        grad = G @ d
        return float(d @ (0.5 * grad + g) / scale), (grad + g) / scale

    constraints = dict(type="eq", fun=lambda z: D @ (z - x) - b[rows] / norm, jac=lambda z: D)
    ans = minimize(
        objective,
        initial,
        bounds=list(zip(lo, hi, strict=True)),
        constraints=[constraints] if len(rows) else [],
        jac=True,
        method="SLSQP",
        options=dict(ftol=min(opt.direct_ftol, 1e-13), maxiter=opt.direct_maxiter),
    )
    msg = str(ans.message)
    steps = int(getattr(ans, "nit", 0))
    trial = checked(ans.x)
    failures = []
    for gap in (min(opt.active_tol, 1e-9), 1e-12, 0.0):
        low, high = trial - lo <= gap, hi - trial <= gap
        # Simultaneous entry on ties. A trial at a narrow interval chooses
        # its nearer end. The dual check rejects a spurious face.
        both = low & high
        low[both] = trial[both] - lo[both] < hi[both] - trial[both]
        high[both] = ~low[both]
        try:
            y = _solve_face(G, g, J, b, x, lo, hi, low, high, opt, tol)
            return certify(y)
        except Failure as exc:
            failures.append(dict(reason=exc.reason, detail=exc.details))
    # Separate numerical infeasibility evidence from optimizer failure.
    proof = linprog(
        np.zeros(len(x)),
        A_eq=D if len(rows) else None,
        b_eq=D @ x + b[rows] / norm if len(rows) else None,
        bounds=list(zip(lo, hi, strict=True)),
        method="highs",
        options=dict(primal_feasibility_tolerance=1e-10),
    )
    reason = "qp_infeasible" if proof.status == 2 else "qp_failed"
    raise Failure(reason, optimizer=msg, faces=failures, lp=str(proof.message))
