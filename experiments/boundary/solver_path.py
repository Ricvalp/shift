"""Pendulum-only fixed coordinate adapter and continuation with torque faces."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from rechunk.geometry.direct import stationarity
from rechunk.geometry.linear import Failure, checked, inf
from rechunk.recovery.transport import MarkovSystem, projection

from .solver_algebra import box_qp, dual_check, failure_detail

UNIT = 3.0  # one numerical unit of v, fixed across all interventions


class System(MarkovSystem):
    """Reuse the legacy rollout, integration, factorization and validation.

    The solver coordinate v = U/3 is independent of the metric and box.
    At S=3 the arithmetic in the adapter is unchanged. The endpoint and
    drift always refer to the original expert, even after shifting.
    """

    def __init__(self, window, source, query, commands, method, *, drift=None):
        self.C, self.S = window.C, window.S
        self.last_s = 0.0
        super().__init__(
            replace(window.dyn, limit=UNIT), source, query, commands, None, method, window.options
        )
        self.target = window.solver_nominal / self.dyn.scale
        self.drift = window.drift if drift is None else drift
        self.log.update(
            target_drift=self.drift.tolist(),
            target=((self.target + self.drift) * self.dyn.scale).tolist(),
            v_scale=UNIT,
            C=self.C,
            S=self.S,
        )

    def _primal(self, x, v):
        psi, end = super()._primal(x, v)
        if self.S != UNIT:
            psi[2::3] *= UNIT / self.S
        return psi, end

    def linearize(self, h, v, dh=None):
        self.last_linearized = (h[0], v)
        z = super().linearize(h, v, dh)
        if self.S != UNIT:
            z.psi[2::3] *= UNIT / self.S
            z.J[2::3] *= UNIT / self.S
        return z

    def prefix(self, s, tangent=False):
        self.last_s = s
        return super().prefix(s, tangent)

    def require_bounds(self, v):
        peak = inf(v) * UNIT
        s = self.last_s
        if self.log.get("trace") and self.method in {"lift", "fixed"}:
            trial = self.log["trace"][-1]
            if not trial["accepted"]:
                # The legacy Bogacki-Shampine routine checks each RK stage
                # *before* prefix(). A new trial starts at k2 even on a
                # rejection/retry or FSAL reuse. Repair stays at the end.
                stage = trial.get("stage_checks", 0)
                trial["stage_checks"] = stage + 1
                a, b = trial["s"], trial["end"]
                s = a + (b - a) * (0.5, 0.75, 1.0)[min(stage, 2)]
                if peak <= self.C:
                    trial["min_slack"] = min(trial.get("min_slack", self.C), self.C - peak)
        if peak > self.C:
            self.log["last_bounds_trial"] = dict(s=s, actions=(v * UNIT).tolist())
            raise Failure("bounds", max_violation=peak - self.C)
        self.log["min_slack"] = min(self.log.get("min_slack", self.C), self.C - peak)

    def finish_slack(self, actions):
        """Report path clearance separately from trials rejected by adaptivity."""
        self.log["trial_min_slack"] = self.log["min_slack"]
        slack = self.C - inf(actions)
        if self.method != "direct":
            slack = min(slack, self.C - inf(self.expert) * UNIT)
        for step in self.log.get("trace", []):
            if step["accepted"]:
                if self.method == "constrained":
                    slack = min(slack, step["first"]["slack"], step["second"]["slack"])
                else:
                    slack = min(slack, step["min_slack"])
        self.log["min_slack"] = slack

    def factor(self, z):
        ans = super().factor(z)
        if self.method == "fixed" and self.S != UNIT:
            # Fixed-action metric is a positive scalar multiple of I/B.
            # Retain exact units in its spectrum, KKT multipliers and solves.
            from .solver_algebra import factor

            ans = factor(np.eye(self.B) * (UNIT / self.S) ** 2 / self.B, z.D, self.options)
            self.log.update(ans.summary)
        return ans

    def fail_point(self, reason):
        point = self.log.get("last_bounds_trial")
        s = point["s"] if reason == "bounds" and point else self.last_s
        self.log.update(
            failed_s=s,
            failed_query=(self.start + s * self.delta).tolist(),
            failed_target=((self.target + s * self.drift) * self.dyn.scale).tolist(),
        )
        if hasattr(self, "last_linearized"):
            t, v = self.last_linearized
            if np.isfinite(v).all() and inf(v) < np.finfo(float).max / UNIT:
                self.log["last_linearization"] = dict(s=t, actions=(v * UNIT).tolist())

    def box(self):
        cap = np.full(self.B, self.C / UNIT)
        return -cap, cap


def bounded_direct(system):
    """Legacy SLSQP, allowing the same physical cap as the other teachers."""
    if system.C == UNIT:
        return projection(system)
    h = system.prefix(1.0)
    opt = system.options
    x0 = system.expert.flatten()
    last = cache = None

    def terms(x):
        nonlocal last, cache
        if last is None or not np.array_equal(x, last):
            z = system.linearize(h, x.reshape(system.expert.shape))
            d = z.psi - system.anchor
            cache = (z, checked(0.5 * d @ d), checked(z.J.T @ d))
            last = x.copy()
        return cache

    selected = system.factor(terms(x0)[0]).rows()
    eq = dict(
        type="eq",
        fun=lambda x: (terms(x)[0].end - system.target)[selected],
        jac=lambda x: terms(x)[0].D[selected],
    )
    box = system.box()
    result = minimize(
        lambda x: terms(x)[1:],
        x0,
        method="SLSQP",
        jac=True,
        bounds=list(zip(*box, strict=True)),
        constraints=[eq] if len(selected) else [],
        callback=lambda x: system.factor(terms(x)[0]),
        options=dict(maxiter=opt.direct_maxiter, ftol=opt.direct_ftol),
    )
    system.log.update(iterations=int(result.nit), optimizer_message=str(result.message))
    if not result.success:
        raise Failure("optimization")
    z, _, g = terms(result.x)
    f = system.factor(z)
    err, active = stationarity(g, z.D[f.rows()], result.x, box, opt.active_tol)
    system.log.update(stationarity=err, active_bounds=active)
    if err > opt.stationarity_tol * max(1.0, inf(g)):
        raise Failure("stationarity")
    v = result.x.reshape(system.expert.shape)
    system.validate(1.0, v)
    return v


def projection_sqp(sys, h, guess, source, record, *, limit):
    """Local nonlinear projection in the box. Sequential Gauss-Newton QPs.

    Stopping requires small *next* step as well as primal, dual and
    complementarity checks at the current iterate. In particular SLSQP
    objective changes alone cannot terminate the precision-profile solve.
    """
    opt = sys.options
    lo, hi = sys.box()
    v = guess.ravel().copy()
    endpoint_tol = max(2e-15, min(1e-10, opt.endpoint_tol * 0.25))
    tangent_tol = min(1e-8, opt.stationarity_tol)
    record.update(repairs=0, repair_distance=0.0)
    prev = None
    for it in range(limit + 1):
        sys.require_bounds(v)
        z = sys.linearize(h, v[:, None])
        sys.factor(z)
        gap = sys.target - z.end
        error = inf(gap)
        g = z.J.T @ (z.psi - source)
        if not it:
            record["before_repair"] = error
        candidate, qp = box_qp(z.M, g, z.D, gap, v, lo, hi, opt)
        distance = inf(candidate - v)
        record.update(after_repair=error, next_step=distance, repairs=it)
        if distance <= tangent_tol and error <= endpoint_tol:
            dual = dual_check(g, z.D, v, lo, hi, min(opt.active_tol, tangent_tol))
            record.update(dual)
            if (
                max(dual[k] for k in ("stationarity", "complementarity", "dual_violation"))
                <= tangent_tol
            ):
                return v[:, None]
        if it == limit:
            raise Failure("projection_iterations", endpoint=error, step=distance)
        # This is deliberately local. Retry the *whole step* when the local
        # SQP diverges, avoiding a long nonlinear repair along a new branch.
        if prev is not None and distance > 4 * max(prev, tangent_tol):
            raise Failure("projection_diverged", previous=prev, step=distance)
        prev = distance
        record["repair_distance"] += distance
        record["last_projection_qp_status"] = qp["status"]
        v = candidate
    raise AssertionError("unreachable")


def _faces(sys, x):
    return set(np.flatnonzero(sys.C / UNIT - np.abs(x.ravel()) <= sys.options.active_tol).tolist())


def _step(sys, s, stop, v, record):
    """Bounded predictor and nonlinear projection from one accepted rollout."""
    h, dx = sys.prefix(s, tangent=True)
    z = sys.linearize(h, v, dx)
    sys.factor(z)
    step = stop - s
    rhs = sys.target - z.end - step * z.dh_end
    next_h = sys.prefix(stop)
    record.update(s=s, end=stop, start_faces=sorted(_faces(sys, v)))
    guess, qp = box_qp(z.M, step * z.mixed, z.D, rhs, v.ravel(), *sys.box(), sys.options)
    record["predictor"] = qp
    record["predictor_step"] = inf(guess - v.ravel())
    proj = projection_sqp(sys, next_h, guess, z.psi, record, limit=sys.options.max_repairs)
    old, new = _faces(sys, v), _faces(sys, proj)
    record.update(
        entries=sorted(new - old), releases=sorted(old - new), slack=sys.C - UNIT * inf(proj)
    )
    if record["repair_distance"] > sys.options.repair_limit:
        raise Failure("large_repair")
    return proj


def constrained(sys, refinement=1, step_tol=None):
    """Step doubling on a local bounded path, retaining the two half steps."""
    opt = sys.options
    s, v = 0.0, sys.expert.copy()
    max_step = opt.max_step / refinement
    size = max_step
    sys.log.update(
        trace=[],
        projection_path=0.0,
        accepted_steps=0,
        rejected_steps=0,
        entries=0,
        releases=0,
        repairs=0,
        max_step=max_step,
        step_tol=step_tol,
        refinement=refinement,
    )
    sys.validate(s, v)
    while s < 1:
        if sys.log["accepted_steps"] >= opt.max_steps * refinement:
            raise Failure("integration", detail="accepted step limit", s=s)
        for retry in range(opt.max_retries + 1):
            end = 1.0 if 1 - s <= size * (1 + 1e-13) else s + size
            mid = (s + end) / 2
            if not s < mid < end or (end - s < opt.min_step and end != 1):
                raise Failure("integration", detail="minimum step", s=s)
            rec = dict(s=s, end=end, accepted=False, full={}, first={}, second={})
            sys.log["trace"].append(rec)
            try:
                full = _step(sys, s, end, v, rec["full"])
                half = _step(sys, s, mid, v, rec["first"])
                fine = _step(sys, mid, end, half, rec["second"])
                scale = (
                    opt.atol + opt.rtol * np.maximum(np.abs(v), np.abs(fine))
                    if step_tol is None
                    else step_tol
                )
                error = inf((fine - full) / scale)
                distance = rec["first"]["repair_distance"] + rec["second"]["repair_distance"]
                rec.update(error=error, discrepancy=inf(fine - full), repair=distance)
                if error > 1:
                    raise Failure("step_disagreement")
                if distance + sys.log["projection_path"] > opt.repair_path_limit:
                    raise Failure("repair_budget")
            except Failure as err:
                rec.update(reason=err.reason, detail=failure_detail(err), failed_s=sys.last_s)
                sys.log["rejected_steps"] += 1
                size = (end - s) / 2
                if size < opt.min_step or retry == opt.max_retries:
                    sys.log.update(last_accepted_s=s, last_accepted_actions=(v * UNIT).tolist())
                    raise
                continue
            rec["accepted"] = True
            sys.log["projection_path"] += distance
            for part in (rec["first"], rec["second"]):
                for key in ("entries", "releases"):
                    sys.log[key] += len(part[key])
                sys.log["repairs"] += part["repairs"]
            sys.log["accepted_steps"] += 1
            size = min(max_step, (end - s) * np.clip(0.9 / np.sqrt(max(error, 1e-12)), 0.5, 2.0))
            s, v = end, fine
            break
    sys.validate(s, v)
    return v
