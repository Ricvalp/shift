"""ReCHUNK on a fully observed Markov system.

Physical states are local coordinates (including an unwrapped angle).
Only the action coordinates seen by the integrator are dimensionless.
There is no redundant 'previous command' in these endpoints.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from ..geometry.continuation import continuation
from ..geometry.derivatives import Rollout
from ..geometry.direct import stationarity
from ..geometry.linear import Factor, Failure, checked, inf
from ..geometry.options import Options
from ..geometry.solver import Result
from .bounded import _faces, constrained_patch


@dataclass(frozen=True)
class Dynamics:
    step: object
    jac: object
    scale: np.ndarray
    limit: float
    angle: int

    def residual(self, x, y):
        dx = np.subtract(x, y, dtype=np.float64)
        angle = dx[..., self.angle]
        dx[..., self.angle] = np.arctan2(np.sin(angle), np.cos(angle))
        return checked(dx / self.scale)

    def distance(self, x, y):
        return np.linalg.norm(self.residual(x, y), axis=-1)

    def path(self, x, actions):
        # Broadcast one initial condition over a batch of independent controls.
        x = np.broadcast_to(np.asarray(x, dtype=np.float64), (*actions.shape[:-2], len(self.scale)))
        seq = [x]
        for u in np.moveaxis(actions, -2, 0):
            x = self.step(x, u)
            seq.append(x)
        return checked(np.stack(seq, axis=-2))


def dynamics(module, model=None):
    step, jac = (module.exact_step, module.exact_jac) if model is None else (model.step, model.jac)
    return Dynamics(step, jac, np.asarray(module.STATE_SCALE), module.ACTION_LIMIT, module.ANGLE)


def pushing_state_weights(geometry, horizon, replan_at):
    """Diagonal costs on the normalized, pre-action states x_0 through x_{B-1}.

    The action cost and full terminal constraint use their original scales.
    In particular, x_K is the state *after* executing K commands.
    """
    from . import pushing

    if geometry == "standard":
        return None
    weights = np.ones((horizon, len(pushing.STATE_SCALE)))
    if geometry == "pose":
        tolerance = [pushing.POS_TOLERANCE, pushing.POS_TOLERANCE, pushing.ANGLE_TOLERANCE]
        weights[:, 2:5] = (pushing.STATE_SCALE[2:5] / tolerance) ** 2
    elif geometry == "rotation":
        weights[:, [pushing.ANGLE, 7]] = 4.0
    elif geometry == "replan":
        if not 0 < replan_at < horizon:
            raise ValueError("Replan geometry needs an intermediate state with 0 < K < B")
        weights[replan_at] = 4.0
    else:
        raise ValueError(f"Unknown pushing geometry {geometry!r}")
    return weights


def sensitivities(A, B):
    """State derivatives w.r.t. [initial state, flattened physical controls].

    Batch single-step Jacobians first, then propagate row blocks causally.
    """
    t, d, a = B.shape
    out = np.zeros((t + 1, d, d + t * a))
    out[0, :, :d] = np.eye(d)
    for k in range(t):
        j = d + k * a
        out[k + 1, :, :j] = A[k] @ out[k, :, :j]
        out[k + 1, :, j : j + a] = B[k]
    return checked(out)


class MarkovSystem:
    """Adapter for the shared adaptive horizontal-lift integrator.

    If a *recorded* target is requested, homotope the target as well as
    the source.  Subtracting s * target_drift inside the constraint keeps
    the initial anchor feasible and accounts for drift in every tangent.
    """

    def __init__(
        self,
        dyn,
        anchor,
        query,
        commands,
        target,
        method,
        options,
        source=None,
        *,
        state_weights=None,
        prefix_dyn=None,
    ):
        self.ad = self
        self.dyn = dyn
        # A prescribed exogenous input can have a different schedule in
        # the prefix and correction. Both maps use the same physical units.
        self.prefix_dyn = dyn if prefix_dyn is None else prefix_dyn
        if self.prefix_dyn.limit != dyn.limit:
            raise ValueError("Prefix and correction must share the same command limit")
        self.start = np.asarray(anchor)
        self.delta = np.asarray(query) - anchor
        self.source = source
        self.method = method
        self.options = options
        self.expert = np.asarray(commands, dtype=np.float64) / dyn.limit
        self.B, self.a = self.expert.shape
        self.d = len(self.start)
        self.state_factors = None
        if state_weights is not None:
            w = np.asarray(state_weights, dtype=np.float64)
            if w.shape != (self.B, self.d) or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError("Expected finite positive weights for each pre-action coordinate")
            if method == "fixed":
                raise ValueError("Fixed action transport has no state weights")
            self.state_factors = np.sqrt(w)
        self.log = dict(
            model_calls=0, derivative_calls=0, max_tangent_residual=0.0, max_kkt_residual=0.0
        )
        self.require_bounds(self.expert)
        if source is not None:
            x0, p0, p1 = source
            for u, x in ((p0, anchor), (p1, query)):
                self.require_bounds(u / dyn.limit)
                self.log["model_calls"] += len(u)
                if inf(self.prefix_dyn.path(x0, u)[-1] - x) > 1e-10:
                    raise ValueError("Inconsistent start or prefix for transport")
        self.prev_rank = None
        self.samples = []
        self.anchor, self.target = self._primal(self.start, self.expert)
        self.drift = (
            np.zeros(self.d) if target is None else dyn.residual(target, self.target * dyn.scale)
        )
        self.log.update(
            target_drift=self.drift.tolist(),
            target=((self.target + self.drift) * dyn.scale).tolist(),
        )

    def prefix(self, s, tangent=False):
        # s is path length parameter, not physical time.
        if self.source is None:
            h = (s, self.start + s * self.delta)
            return (h, self.delta) if tangent else h
        # A pushing query comes from a prefix of physical commands. Interpolate
        # the commands and differentiate the reached state along that path.
        x0, p0, p1 = self.source
        du = p1 - p0
        u = p0 if s == 0 else p1 if s == 1 else p0 + s * du
        states = self.prefix_dyn.path(x0, u)
        self.log["model_calls"] += len(u)
        h = s, states[-1]
        if not tangent:
            return h
        self.log["derivative_calls"] += len(u)
        Fx, Fu = self.prefix_dyn.jac(states[:-1], u)
        dh = np.zeros(self.d)
        for A, B, dp in zip(Fx, Fu, du, strict=True):
            dh = A @ dh + B @ dp
        return h, checked(dh)

    def _embedding(self, states, v):
        x = states[:-1] / self.dyn.scale
        if self.state_factors is not None:
            x *= self.state_factors
        return np.c_[x, v].ravel() / np.sqrt(self.B)

    def _primal(self, x, v):
        self.log["model_calls"] += self.B
        states = self.dyn.path(x, v * self.dyn.limit)
        return self._embedding(states, v), states[-1] / self.dyn.scale

    def values(self, h, v):
        s, x = h
        psi, end = self._primal(x, v)
        return psi, end - s * self.drift

    def linearize(self, h, v, dh=None):
        s, x = h
        self.log["model_calls"] += self.B
        self.log["derivative_calls"] += self.B
        u = v * self.dyn.limit
        X = self.dyn.path(x, u)
        A, B = self.dyn.jac(X[:-1], u)
        L = sensitivities(A, B) / self.dyn.scale[None, :, None]
        # Weight both initial-state and action derivatives before taking
        # J'J and J' dh_psi. L[-1] belongs exclusively to the endpoint.
        if self.state_factors is not None:
            L[:-1] *= self.state_factors[..., None]
        m = self.d
        F = L[:, :, m:] * self.dyn.limit
        J = np.concatenate([F[:-1], np.eye(u.size).reshape(self.B, self.a, -1)], axis=1)
        de = dp = None
        if dh is not None:
            dot = L[:, :, :m] @ dh
            de = dot[-1] - self.drift
            dp = np.c_[dot[:-1], np.zeros_like(v)].ravel() / np.sqrt(self.B)
        return Rollout(
            self._embedding(X, v),
            X[-1] / self.dyn.scale - s * self.drift,
            J.reshape(-1, u.size) / np.sqrt(self.B),
            F[-1],
            dp,
            de,
        )

    def require_bounds(self, v):
        if inf(v) > 1.0:
            raise Failure("bounds", max_violation=inf(v) - 1.0)

    def factor(self, z):
        o = self.options
        M = np.eye(self.expert.size) / self.B if self.method == "fixed" else z.M
        f = Factor(
            M, z.D, rank_rtol=o.rank_rtol, rank_margin=o.rank_margin, max_condition=o.max_condition
        )
        self.log.update(f.summary)
        if self.prev_rank is not None and f.rank != self.prev_rank:
            raise Failure("rank_change", expected=self.prev_rank, rank=f.rank)
        self.prev_rank = f.rank
        return f

    def direction(self, z, factor, rhs, mixed=None):
        sol = factor.solve(rhs, mixed, compatibility_tol=self.options.compatibility_tol)
        self.log["max_tangent_residual"] = max(sol.residual, self.log["max_tangent_residual"])
        self.log["max_kkt_residual"] = max(sol.stationarity, self.log["max_kkt_residual"])
        return sol.velocity.reshape(self.expert.shape)

    def validate(self, s, u, save=False):
        self.require_bounds(u)
        psi, end = self.values(self.prefix(s), u)
        err = inf(end - self.target)
        if s == 1:
            self.log.update(
                endpoint_error=err, objective=0.5 * float(checked(np.sum((psi - self.anchor) ** 2)))
            )
        if err > self.options.endpoint_tol:
            raise Failure("endpoint", s=s, error=err)
        if save:
            self.samples.append(dict(s=s, u=u * self.dyn.limit))


class BoundedSystem(MarkovSystem):
    """Keep the original action scaling, source path, drift and endpoint."""

    @property
    def C(self):
        return self.dyn.limit

    def box(self):
        cap = np.ones(self.expert.size)
        return -cap, cap

    def prefix(self, s, tangent=False):
        self.last_s = s
        return super().prefix(s, tangent)

    def require_bounds(self, v):
        super().require_bounds(v)
        # The final successful bounds check of an accepted smooth trial
        # is at its endpoint, including any accepted nonlinear repair.
        trace = self.log.get("trace")
        if trace and not self.log["bounded_attempted"] and not trace[-1]["accepted"]:
            trace[-1].update(
                end_faces=sorted(_faces(self, v)), slack=self.C - self.dyn.limit * inf(v)
            )


def projection(system):
    """Minimize actual rollout displacement. Check all rows and box-aware KKT."""
    h = system.prefix(1.0)
    opt = system.options
    x0 = system.expert.flatten()
    last = None
    cache = None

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
    result = minimize(
        lambda x: terms(x)[1:],
        x0,
        method="SLSQP",
        jac=True,
        bounds=[(-1.0, 1.0)] * len(x0),
        constraints=[eq] if len(selected) else [],
        callback=lambda x: system.factor(terms(x)[0]),
        options=dict(maxiter=opt.direct_maxiter, ftol=opt.direct_ftol),
    )
    system.log.update(iterations=int(result.nit), optimizer_message=str(result.message))
    if not result.success:
        raise Failure("optimization")
    z, _, g = terms(result.x)
    f = system.factor(z)
    unit = np.ones_like(x0)
    err, active = stationarity(g, z.D[f.rows()], result.x, (-unit, unit), opt.active_tol)
    system.log.update(stationarity=err, active_bounds=active)
    if err > opt.stationarity_tol * max(1.0, inf(g)):
        raise Failure("stationarity")
    v = result.x.reshape(system.expert.shape)
    system.validate(1.0, v)
    return v


_DEFAULT_OPTIONS = Options()


def correct(
    dyn,
    anchor,
    query,
    commands,
    method,
    *,
    target=None,
    source=None,
    options=_DEFAULT_OPTIONS,
    state_weights=None,
    bounded_max_steps=None,
):
    if method not in {"direct", "fixed", "lift", "constrained"}:
        raise ValueError(method)
    if bounded_max_steps is not None and method != "constrained":
        raise ValueError("A bounded restart budget requires constrained PATCH")
    begin = perf_counter()
    log = {}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            adapter = BoundedSystem if method == "constrained" else MarkovSystem
            system = adapter(
                dyn,
                anchor,
                query,
                commands,
                target,
                method,
                options,
                source,
                state_weights=state_weights,
            )
            log = system.log
            if method == "constrained":
                v = constrained_patch(system, begin, bounded_max_steps=bounded_max_steps)
            elif method == "direct":
                v = projection(system)
            else:
                v = continuation(system, None)
            actions = checked(v * dyn.limit)
            reason = "ok"
    except (Failure, FloatingPointError, np.linalg.LinAlgError) as err:
        actions = None
        reason = err.reason if isinstance(err, Failure) else type(err).__name__
        log["detail"] = str(err.details) if isinstance(err, Failure) else str(err)
    log.update(seconds=perf_counter() - begin, method=method)
    return Result(actions is not None, reason, actions, log, [])
