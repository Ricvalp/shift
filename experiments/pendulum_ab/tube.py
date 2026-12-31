"""B3. Local PATCH transport with a Euclidean endpoint ball and torque box.

The continuation schedule mirrors experiments.boundary.solver_path.constrained.
Only the endpoint constraint changes. The frozen model supplies every derivative.
"""

from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, minimize

from experiments.boundary.methods import NUMERIC, Window
from experiments.boundary.solver_algebra import failure_detail
from experiments.boundary.solver_path import UNIT, System, _faces
from rechunk.geometry.linear import Failure, checked, inf
from rechunk.geometry.solver import Result


def _norm(r):
    return float(checked(np.linalg.norm(r)))


def _kkt(g, D, r, x, lo, hi, radius, multiplier, tol):
    """Use the dual of ||r|| <= radius and eliminate the two box multipliers."""
    distance = _norm(r)
    if multiplier < 0 or (multiplier and not distance):
        raise Failure("tube_dual")
    reduced = checked(g + (multiplier / distance) * (D.T @ r)) if multiplier else checked(g)
    lower = np.where(x - lo <= tol, np.maximum(reduced, 0), 0)
    upper = np.where(hi - x <= tol, np.maximum(-reduced, 0), 0)
    return dict(
        stationarity=inf(reduced - lower + upper) / max(1.0, inf(g)),
        complementarity=max(
            inf((x - lo) * lower),
            inf((hi - x) * upper),
            abs(float(checked(multiplier * (distance - radius)))),
        ),
        tube_dual=float(multiplier),
        endpoint=distance,
    )


def _face(M, g, D, r, v, lo, hi, low, high, radius, opt, tol):
    """Solve on a specified box face, leaving the other coordinates free.

    Whiten the metric. In those coordinates the ball projection has a single
    scalar secular equation. Retain the full residual normal to range(D_free).
    """
    y = v.copy()
    y[low], y[high] = lo[low], hi[high]
    free = ~(low | high)
    if not free.any():
        if _norm(r + D @ (y - v)) > radius:
            raise Failure("tube_face_gap")
        return y, 0.0

    L = checked(np.linalg.cholesky(M[free][:, free]))
    p = solve_triangular(L, checked(-(M @ (y - v) + g)[free]), lower=True)
    y[free] += solve_triangular(L.T, checked(p))
    e = checked(r + D @ (y - v))
    if _norm(e) <= radius:
        return y, 0.0

    W = solve_triangular(L, D[:, free].T, lower=True).T
    U, s, Vt = np.linalg.svd(checked(W), full_matrices=False)
    keep = s > 0
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    a = U.T @ e
    tail = _norm(e - U @ a)
    if not len(s) or tail > radius:
        raise Failure("tube_face_gap", irreducible=tail)
    if tail == radius:
        # A nonzero projected residual requires an infinite multiplier here.
        raise Failure("tube_face_tangent", irreducible=tail)

    ratios = (s / s[0]) ** 2

    # t = lambda * sigma_max^2, lambda for (||r||^2 - radius^2)/2.
    def secular(goal):
        length = np.sqrt((goal - tail) * (goal + tail))
        if length <= 0:
            raise Failure("tube_face_precision")

        def residual(t):
            return _norm(a / (1 + t * ratios)) - length

        top = float(checked(max(1.0, 2 * _norm(a) / length) / ratios.min()))
        if residual(0) <= 0 or residual(top) > 0:
            raise Failure("tube_face_bracket")
        t, root = brentq(
            residual,
            0,
            top,
            xtol=1e-14,
            rtol=1e-13,
            maxiter=opt.direct_maxiter,
            full_output=True,
            disp=False,
        )
        if not root.converged:
            raise Failure("tube_face_iterations")
        return t, checked(t / s[0] ** 2)

    # Guard the inclusive boundary against roundoff on replay. A weak control
    # direction can amplify this offset in the complementarity residual.
    margin = min(1e-10, 1e-8 * radius, (radius - tail) * 0.5)
    t, lam = secular(radius - margin)
    if margin * lam * radius > tol / 4:
        t, lam = secular(radius - tol / (4 * lam * radius))
    correction = checked(Vt.T @ ((lam * s) * (a / (1 + t * ratios))))
    y[free] -= solve_triangular(L.T, correction)
    return checked(y), float(checked(lam * _norm(r + D @ (y - v))))


def _qp(M, g, D, r, v, lo, hi, radius, opt):
    """Minimize 1/2 d'Md + g'd, ||r + Dd|| <= radius, lo <= v+d <= hi.

    Try the unrestricted solution and simultaneous face entry first. For
    ambiguous faces SLSQP may propose active indices. Every returned command
    is recomputed analytically on that face and independently certified.
    """
    for a in (M, g, D, r, v, lo, hi):
        checked(a)
    if np.any(v < lo) or np.any(v > hi):
        raise Failure("bounds")
    # Match the hard box QP's certificate ceiling, including its factor of five.
    tol = 5 * min(1e-10, opt.stationarity_tol, opt.compatibility_tol)

    def solve(low, high):
        y, mu = _face(M, g, D, r, v, lo, hi, low, high, radius, opt, tol)
        if np.any(y < lo) or np.any(y > hi):
            return y, None
        grad = checked(M @ (y - v) + g)
        endpoint = checked(r + D @ (y - v))
        # At a box vertex the face minimizer itself may touch the sphere.
        # There are then no free columns to identify the radial dual. Choose
        # the least nonnegative value required by the active bound signs and
        # still check *all* the KKT conditions, including any free coordinates.
        distance = _norm(endpoint)
        if not mu and distance > 0 and radius - distance <= tol:
            normal = checked(D.T @ (endpoint / distance))
            needed = (low & (grad < 0) & (normal > 0)) | (high & (grad > 0) & (normal < 0))
            if needed.any():
                mu = float(checked(np.max(-grad[needed] / normal[needed])))
        metrics = _kkt(grad, D, endpoint, y, lo, hi, radius, mu, min(opt.active_tol, tol))
        if (
            metrics["endpoint"] > radius
            or metrics["stationarity"] > tol
            or metrics["complementarity"] > tol
        ):
            raise Failure("tube_qp_kkt", **metrics)
        return y, metrics

    low = high = np.zeros(len(v), dtype=bool)
    y, metrics = solve(low, high)
    if metrics is not None:
        return y, dict(metrics, status="free")
    failures = []
    for _ in range(min(len(v), 4)):
        low, high = low | (y < lo), high | (y > hi)
        try:
            y, metrics = solve(low, high)
        except Failure as err:
            failures.append(dict(reason=err.reason, detail=failure_detail(err)))
            break
        if metrics is not None:
            return y, dict(metrics, status="face")

    scale = max(inf(g), inf(M @ (y - v)), 1e-10)

    def objective(x):
        d = x - v
        grad = M @ d
        return float(checked(d @ (0.5 * grad + g) / scale)), checked((grad + g) / scale)

    def inequality(x):
        e = r + D @ (x - v)
        return float(checked((radius**2 - e @ e) / (2 * radius)))

    constraint = dict(
        type="ineq", fun=inequality, jac=lambda x: checked(-(r + D @ (x - v)) @ D / radius)
    )
    ans = minimize(
        objective,
        v,
        jac=True,
        method="SLSQP",
        constraints=[constraint],
        bounds=list(zip(lo, hi, strict=True)),
        options=dict(ftol=min(opt.direct_ftol, 1e-13), maxiter=opt.direct_maxiter),
    )
    status = dict(status="slsqp_face", optimizer=str(ans.message), iterations=int(ans.nit))
    x = checked(ans.x)
    for gap in (opt.active_tol, min(opt.active_tol, 1e-11), 0.0):
        low, high = x - lo <= gap, hi - x <= gap
        if np.any(low & high):
            continue
        try:
            y, metrics = solve(low, high)
            if metrics is not None:
                return y, dict(metrics, **status)
            failures.append(dict(reason="tube_qp_box"))
        except Failure as err:
            failures.append(dict(reason=err.reason, detail=failure_detail(err)))
    raise Failure("tube_qp_failed", faces=failures, **status)


def _step(sys, s, stop, v, record, radius):
    """Predict, then project onto the nonlinear feasible set at stop."""
    opt = sys.options
    tol = min(1e-8, opt.stationarity_tol)
    lo, hi = sys.box()
    h, dx = sys.prefix(s, tangent=True)
    z = sys.linearize(h, v, dx)
    sys.factor(z)
    step = stop - s
    previous = z.psi
    old = _faces(sys, v)
    next_h = sys.prefix(stop)
    record.update(s=s, end=stop, start_faces=sorted(old), repair_distance=0.0)

    sys.log["tube_qps"] += 1
    x, predictor = _qp(
        z.M,
        step * z.mixed,
        z.D,
        z.end - sys.target + step * z.dh_end,
        v.ravel(),
        lo,
        hi,
        radius,
        opt,
    )
    record.update(predictor=predictor, predictor_step=inf(x - v.ravel()))
    prev = None
    for it in range(opt.max_repairs + 1):
        sys.require_bounds(x)
        z = sys.linearize(next_h, x[:, None])
        sys.factor(z)
        r = checked(z.end - sys.target)
        g = checked(z.J.T @ (z.psi - previous))
        error = _norm(r)
        if it == 0:
            record["before_repair"] = error
        record.update(repairs=it, after_repair=error)
        sys.log["tube_qps"] += 1
        candidate, metrics = _qp(z.M, g, z.D, r, x, lo, hi, radius, opt)
        distance = inf(candidate - x)
        record["next_step"] = distance
        if distance <= tol and error <= radius:
            cert = _kkt(
                g, z.D, r, x, lo, hi, radius, metrics["tube_dual"], min(opt.active_tol, tol)
            )
            record.update(cert)
            kkt = max(cert["stationarity"], cert["complementarity"])
            if kkt <= tol:
                new = _faces(sys, x)
                record.update(
                    entries=sorted(new - old),
                    releases=sorted(old - new),
                    slack=sys.C - UNIT * inf(x),
                )
                sys.log["max_kkt_residual"] = max(sys.log["max_kkt_residual"], kkt)
                return x[:, None]
        if it == opt.max_repairs:
            raise Failure("projection_iterations", endpoint=error, step=distance)
        if prev is not None and distance > 4 * max(prev, tol):
            raise Failure("projection_diverged", previous=prev, step=distance)
        prev = distance
        record["repair_distance"] += distance
        if record["repair_distance"] > opt.repair_limit:
            raise Failure("large_repair")
        x = candidate


def _validate(sys, s, v, radius):
    sys.require_bounds(v)
    psi, end = sys.values(sys.prefix(s), v)
    error = _norm(end - sys.target)
    if s == 1:
        sys.log.update(
            endpoint_error=error, objective=0.5 * float(checked(np.sum((psi - sys.anchor) ** 2)))
        )
    if error > radius:
        raise Failure("endpoint", s=s, error=error)


def _transport(sys, radius):
    """Keep the two half steps after comparison with an independent full step."""
    opt = sys.options
    s, v = 0.0, sys.expert.copy()
    size = opt.max_step
    log = sys.log
    _validate(sys, s, v, radius)
    while s < 1:
        if log["accepted_steps"] >= opt.max_steps:
            raise Failure("integration", detail="accepted step limit", s=s)
        for retry in range(opt.max_retries + 1):
            end = 1.0 if 1 - s <= size * (1 + 1e-13) else s + size
            mid = (s + end) / 2
            if not s < mid < end or (end - s < opt.min_step and end != 1):
                raise Failure("integration", detail="minimum step", s=s)
            rec = dict(s=s, end=end, accepted=False, full={}, first={}, second={})
            log["trace"].append(rec)
            try:
                full = _step(sys, s, end, v, rec["full"], radius)
                half = _step(sys, s, mid, v, rec["first"], radius)
                fine = _step(sys, mid, end, half, rec["second"], radius)
                scale = opt.atol + opt.rtol * np.maximum(np.abs(v), np.abs(fine))
                error = inf((fine - full) / scale)
                distance = rec["first"]["repair_distance"] + rec["second"]["repair_distance"]
                rec.update(error=error, discrepancy=inf(fine - full), repair=distance)
                if error > 1:
                    raise Failure("step_disagreement")
                if distance + log["projection_path"] > opt.repair_path_limit:
                    raise Failure("repair_budget")
            except Failure as err:
                rec.update(reason=err.reason, detail=failure_detail(err), failed_s=sys.last_s)
                log["rejected_steps"] += 1
                size = (end - s) / 2
                if size < opt.min_step or retry == opt.max_retries:
                    log.update(last_accepted_s=s, last_accepted_actions=(v * UNIT).tolist())
                    raise
                continue
            rec["accepted"] = True
            log["projection_path"] += distance
            for part in (rec["first"], rec["second"]):
                for key in ("entries", "releases"):
                    log[key] += len(part[key])
                log["repairs"] += part["repairs"]
                log["tube_contacts"] += int(part["tube_dual"] > 0)
                log["max_tube_error"] = max(log["max_tube_error"], part["endpoint"])
            log["accepted_steps"] += 1
            size = min(
                opt.max_step, (end - s) * np.clip(0.9 / np.sqrt(max(error, 1e-12)), 0.5, 2.0)
            )
            s, v = end, fine
            break
    _validate(sys, s, v, radius)
    return v


def correct(window: Window, query, epsilon) -> Result:
    """Transport in the local winding selected by Window, without a fallback."""
    begin = perf_counter()
    radius = float(epsilon)
    q = np.asarray(query, dtype=float)
    if q.shape != (2,) or not 0 < radius < np.pi / window.dyn.scale[window.dyn.angle]:
        raise ValueError("Expected (2,) query and a positive radius below half an angular turn")
    log = dict(model_calls=0, derivative_calls=0, min_slack=window.C - inf(window.U))
    sys = actions = None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            sys = System(window, window.anchor, checked(q), window.U, "constrained")
            log = sys.log
            log.pop("max_tangent_residual")  # No linear tangent equality is imposed here.
            log.update(
                trace=[],
                projection_path=0.0,
                accepted_steps=0,
                rejected_steps=0,
                entries=0,
                releases=0,
                repairs=0,
                tube_qps=0,
                tube_contacts=0,
                max_tube_error=0.0,
                max_step=sys.options.max_step,
            )
            actions = checked(UNIT * _transport(sys, radius))
            sys.finish_slack(actions)
            reason = "ok"
    except NUMERIC as err:
        actions = None
        reason = err.reason if isinstance(err, Failure) else type(err).__name__
        log.update(detail=failure_detail(err))
        if sys is not None:
            sys.fail_point(reason)
    log.update(method="tube", reason=reason, tube_radius=radius, seconds=perf_counter() - begin)
    return Result(actions is not None, reason, actions, log, [])
