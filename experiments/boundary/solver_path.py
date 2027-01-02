"""Pendulum fixed coordinate adapter and torque-limited direct projection."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from rechunk.geometry.direct import stationarity
from rechunk.geometry.linear import Failure, checked, inf
from rechunk.recovery.bounded import _faces as _faces
from rechunk.recovery.bounded import constrained as constrained
from rechunk.recovery.bounded import projection_sqp as projection_sqp
from rechunk.recovery.transport import MarkovSystem, projection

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
