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

    def __init__(self, dyn, anchor, query, commands, target, method, options, source=None):
        self.ad = self
        self.dyn = dyn
        self.start = np.asarray(anchor)
        self.delta = np.asarray(query) - anchor
        self.source = source
        self.method = method
        self.options = options
        self.expert = np.asarray(commands, dtype=np.float64) / dyn.limit
        self.B, self.a = self.expert.shape
        self.d = len(self.start)
        self.log = dict(
            model_calls=0, derivative_calls=0, max_tangent_residual=0.0, max_kkt_residual=0.0
        )
        self.require_bounds(self.expert)
        if source is not None:
            x0, p0, p1 = source
            for u, x in ((p0, anchor), (p1, query)):
                self.require_bounds(u / dyn.limit)
                if inf(dyn.path(x0, u)[-1] - x) > 1e-10:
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
        states = self.dyn.path(x0, u)
        self.log["model_calls"] += len(u)
        h = s, states[-1]
        if not tangent:
            return h
        self.log["derivative_calls"] += len(u)
        Fx, Fu = self.dyn.jac(states[:-1], u)
        dh = np.zeros(self.d)
        for A, B, dp in zip(Fx, Fu, du, strict=True):
            dh = A @ dh + B @ dp
        return h, checked(dh)

    def _primal(self, x, v):
        self.log["model_calls"] += self.B
        states = self.dyn.path(x, v * self.dyn.limit)
        psi = np.c_[states[:-1] / self.dyn.scale, v].ravel() / np.sqrt(self.B)
        return psi, states[-1] / self.dyn.scale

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
        m = self.d
        F = L[:, :, m:] * self.dyn.limit
        J = np.concatenate([F[:-1], np.eye(u.size).reshape(self.B, self.a, -1)], axis=1)
        psi = np.c_[X[:-1] / self.dyn.scale, v].ravel()
        de = dp = None
        if dh is not None:
            dot = L[:, :, :m] @ dh
            de = dot[-1] - self.drift
            dp = np.c_[dot[:-1], np.zeros_like(v)].ravel() / np.sqrt(self.B)
        return Rollout(
            psi / np.sqrt(self.B),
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
    dyn, anchor, query, commands, method, *, target=None, source=None, options=_DEFAULT_OPTIONS
):
    if method not in {"direct", "fixed", "lift"}:
        raise ValueError(method)
    begin = perf_counter()
    log = {}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            system = MarkovSystem(dyn, anchor, query, commands, target, method, options, source)
            log = system.log
            v = projection(system) if method == "direct" else continuation(system, None)
            actions = checked(v * dyn.limit)
            reason = "ok"
    except (Failure, FloatingPointError, np.linalg.LinAlgError) as err:
        actions = None
        reason = err.reason if isinstance(err, Failure) else type(err).__name__
        log["detail"] = str(err.details) if isinstance(err, Failure) else str(err)
    log.update(seconds=perf_counter() - begin, method=method)
    return Result(actions is not None, reason, actions, log, [])
