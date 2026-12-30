"""Opt-in boundary studies. Every Window owns a single expert and target pair."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from rechunk.geometry.continuation import continuation
from rechunk.geometry.linear import Failure, checked, inf
from rechunk.geometry.options import Options
from rechunk.geometry.solver import Result
from rechunk.recovery import pendulum
from rechunk.recovery.transport import Dynamics, dynamics, sensitivities

from . import solver_algebra as alg
from .solver_path import UNIT, System, bounded_direct, constrained, projection_sqp

NUMERIC = (Failure, np.linalg.LinAlgError, FloatingPointError, OverflowError)
_DEFAULT = Options()
COUNTERS = ("model_calls", "derivative_calls")


def _reason(err):
    return err.reason if isinstance(err, Failure) else type(err).__name__


def _count(dest, src):
    for k in COUNTERS:
        dest[k] = dest.get(k, 0) + src.get(k, 0)


@dataclass(frozen=True)
class _Gravity:
    """Same two RK4 substeps as the reference plant, with variable model g."""

    g: float

    def _advance(self, x, u, tangent):
        x, u = pendulum._inputs(x, u)
        y = x[..., None]
        if tangent:
            y = np.concatenate((y, np.broadcast_to(np.eye(2, 3), (*x.shape, 3))), axis=-1)

        def f(z):
            rates = np.empty_like(z)
            rates[..., 0, :] = z[..., 1, :]
            q = z[..., 0, 0]
            rates[..., 1, 0] = u[..., 0] - self.g * np.sin(q)
            if tangent:
                rates[..., 1, 1:] = (-self.g * np.cos(q))[..., None] * z[..., 0, 1:]
                rates[..., 1, 3] += 1
            return rates

        dt = pendulum.DT / 2
        for _ in range(2):
            k1 = f(y)
            k2 = f(y + dt / 2 * k1)
            k3 = f(y + dt / 2 * k2)
            k4 = f(y + dt * k3)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return checked(y)

    def step(self, x, u):
        return self._advance(x, u, False)[..., 0]

    def jac(self, x, u):
        z = self._advance(x, u, True)
        return z[..., 1:3], z[..., 3:4]


def model(C=3.0, gravity_offset=0.0) -> Dynamics:
    """Physical actions and fixed evaluation scale, including for wrong models."""
    if not np.isfinite(C) or C <= 0 or not np.isfinite(gravity_offset) or gravity_offset <= -1:
        raise ValueError("positive correction cap and model gravity required")
    shifted = _Gravity(pendulum.G * (1 + gravity_offset)) if gravity_offset else None
    return replace(dynamics(pendulum, shifted), limit=float(C))


def _attempt(window, source, query, commands, method, refinement, step_tol, *, drift=None):
    begin = perf_counter()
    log = dict(model_calls=0, derivative_calls=0, min_slack=window.C - inf(commands))
    system = None
    actions = None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            system = System(window, source, query, commands, method, drift=drift)
            log = system.log
            if method == "direct":
                if window.options.endpoint_tol < 1e-8:
                    log["precision_projection"] = {}
                    h = system.prefix(1.0)
                    v = projection_sqp(
                        system,
                        h,
                        system.expert,
                        system.anchor,
                        log["precision_projection"],
                        limit=system.options.direct_maxiter,
                    )
                    system.validate(1.0, v)
                else:
                    v = bounded_direct(system)
            elif method == "constrained":
                v = constrained(system, refinement, step_tol)
            else:
                v = continuation(system, None)
            actions = checked(v * UNIT)
            system.finish_slack(actions)
            reason = "ok"
    except NUMERIC as err:
        actions = None
        reason = _reason(err)
        log.update(detail=alg.failure_detail(err))
        if system is not None:
            system.fail_point(reason)
    log.update(seconds=perf_counter() - begin, method=method, reason=reason)
    return Result(actions is not None, reason, actions, log, [])


class Window:
    """One local physical comparison. All offsets are physical unless specified."""

    def __init__(self, dyn, anchor, commands, target=None, S=3.0, options=_DEFAULT):
        begin = perf_counter()
        self.dyn = dyn
        self.C = dyn.limit
        self.S = float(S)
        self.options = options
        self.U = checked(np.asarray(commands, dtype=float))
        self.anchor = checked(np.asarray(anchor, dtype=float))
        self.B = len(self.U)
        if self.U.shape != (self.B, 1) or not self.B or self.anchor.shape != (2,):
            raise ValueError("expected controls (B,1) and anchor (2,)")
        if not (np.isfinite(S) and S > 0) or inf(self.U) > self.C:
            raise ValueError("invalid action scale or out-of-box demonstration")
        self.states = dyn.path(self.anchor, self.U)
        self.nominal = self.states[-1]
        # Follow the same representative and preconditioning as MarkovSystem.
        # A non-float32 input may move by one ulp in the legacy U/3 chart.
        # Keep the physical replay for decomposition, the original chart
        # for legacy recorded-target continuation, and never retarget from
        # a displaced chunk. Replay-target runs always use the physical map.
        roundtrip = self.U / UNIT * UNIT
        self.roundtrip_call = target is not None and not np.array_equal(roundtrip, self.U)
        self.solver_nominal = (
            dyn.path(self.anchor, roundtrip)[-1] if self.roundtrip_call else self.nominal
        )
        base = self.solver_nominal / dyn.scale
        self.drift = np.zeros(2) if target is None else dyn.residual(target, base * dyn.scale)
        self.target = self.nominal if target is None else (base + self.drift) * dyn.scale
        self._block = None
        self._info = None
        self._setup_seconds = perf_counter() - begin

    def _linear(self, states, commands):
        """One derivative pass. State Jacobians take physical inputs, return scaled outputs."""
        A, B = self.dyn.jac(states[:-1], commands)
        d = sensitivities(A, B) / self.dyn.scale[None, :, None]
        Gx = d[:, :, :2] * self.dyn.scale
        Gu = d[:, :, 2:]
        F = np.empty((self.B, 3, self.B))
        F[:, :2], F[:, 2] = Gu[:-1], np.eye(self.B) / self.S
        H = np.zeros((self.B, 3, 2))
        H[:, :2] = Gx[:-1]
        return alg.blocks(
            F.reshape(-1, self.B) / np.sqrt(self.B),
            H.reshape(-1, 2) / np.sqrt(self.B),
            Gu[-1],
            Gx[-1],
            self.drift,
            self.options,
        )

    def blocks(self):
        if self._block is None:
            self._block = self._linear(self.states, self.U)
        return self._block

    def _masks(self, tol):
        slack = self.C - np.abs(self.U.ravel())
        width = tol * max(1.0, self.C)
        active = slack <= width
        return active, (~active) & (slack <= 10 * width)

    def diagnostics(self):
        if self._info is not None:
            return self._info
        start = perf_counter()
        U = self.U.ravel()
        active, near = self._masks(1e-10)
        index = np.flatnonzero(active)
        slack = self.C - abs(U)
        info = dict(
            active=index.tolist(),
            signs=np.sign(U[index]).tolist(),
            near=np.flatnonzero(near).tolist(),
            active_tol=1e-10 * max(1.0, self.C),
            slack=slack.tolist(),
            min_slack=float(slack.min()),
            gamma=None,
            rho_lin=None,
            rank=None,
            condition=None,
            inward=None,
            inward_polar=None,
            free_rank=None,
            unrestricted=not active.any(),
            derivative_calls=self.B,
            model_calls=self.B * (1 + self.roundtrip_call),
            roundtrip_offset=(self.solver_nominal - self.nominal).tolist(),
            drift=self.drift.tolist(),
            ok=False,
        )
        try:
            blk = self.blocks()
            info.update(
                blk.log,
                J=blk.J.tolist(),
                A=blk.A.tolist(),
                N=blk.N.tolist(),
                G=blk.G.tolist(),
                L=blk.L.tolist(),
                drift_action=blk.drift_action.tolist(),
                unshifted_reserve=alg.reserve(U, blk, self.C),
            )
            info.update(alg.inward(U, blk.J, active, 1e-9))
            tightened, _ = self._masks(1e-12)
            info["tight"] = dict(
                alg.inward(U, blk.J, tightened, 1e-10), active=np.flatnonzero(tightened).tolist()
            )
            info.update(alg.capacity(U, blk, self.C), ok=True)
        except NUMERIC as err:
            info.update(reason=_reason(err), detail=alg.failure_detail(err))
        self._info = dict(info, seconds=self._setup_seconds + perf_counter() - start)
        return self._info

    def direction(self, query, include_penalties=True):
        """Two tolerances on the same initial tangent. No end-of-path information."""
        start = perf_counter()
        dx = (np.asarray(query) - self.anchor) / self.dyn.scale
        penalties = include_penalties and self.S == 3 and self.C == 3
        out = dict(
            feasible=None,
            blocked=None,
            blocked_fixed=None,
            blocked_9=None,
            blocked_99=None,
            blocked_999=None,
            outward=None,
            ok=False,
        )
        try:
            for tol, suffix in ((1e-10, ""), (1e-12, "_tight")):
                data = alg.demand(
                    self.blocks(),
                    self.U.ravel(),
                    self.C,
                    dx,
                    self.drift,
                    *self._masks(tol),
                    tol,
                    self.options,
                    penalties,
                    S=self.S,
                )
                out.update({k + suffix: v for k, v in data.items()})
            out["ok"] = True
        except NUMERIC as err:
            out.update(reason=_reason(err), detail=alg.failure_detail(err))
        return dict(out, seconds=perf_counter() - start)

    def _reference_summary(self, commands, states, record):
        delta = np.c_[
            (states[:-1] - self.states[:-1]) / self.dyn.scale, (commands - self.U) / self.S
        ]
        error = inf((states[-1] - self.nominal) / self.dyn.scale)
        record.update(
            actions=commands.tolist(),
            nominal_change=float(np.linalg.norm(delta) / np.sqrt(self.B)),
            endpoint_error=error,
            shift_inf=inf(commands - self.U),
            min_slack=self.C - inf(commands),
            speed_trace=states[:, 1].tolist(),
            before_slack=(self.C - abs(self.U.ravel())).tolist(),
            after_slack=(self.C - abs(commands.ravel())).tolist(),
        )
        if error > self.options.endpoint_tol or record["min_slack"] < 0:
            raise Failure("invalid_reference")

    def _repair(self, provisional, record, total):
        sys = System(self, self.anchor, self.anchor, provisional, "repair", drift=np.zeros(2))
        try:
            record["projection"] = {}
            v = projection_sqp(
                sys,
                sys.prefix(0.0),
                sys.expert,
                sys.anchor,
                record["projection"],
                limit=self.options.max_repairs,
            )
            commands = checked(v * UNIT)
            states = self.dyn.path(self.anchor, commands)
            sys.log["model_calls"] += self.B
            record["repair_inf"] = inf(commands - provisional)
            self._reference_summary(commands, states, record)
            sys.log["derivative_calls"] += self.B
            blk = self._linear(states, commands)
            record.update(
                reserve_after=alg.reserve(commands.ravel(), blk, self.C),
                L_after=blk.L.tolist(),
                drift_action_after=blk.drift_action.tolist(),
            )
            return commands
        finally:
            _count(total, sys.log)

    def _original(self, report):
        self._reference_summary(self.U, self.states, report)
        report.update(
            skipped=True, repair_inf=0.0, reserve_after=self.diagnostics()["unshifted_reserve"]
        )
        return self.U

    def _zero_check(self, report, commands):
        # The vertical leg must remain on the replay fiber, including when
        # the operational recorded target later introduces nonzero drift.
        zero = _attempt(
            self, self.anchor, self.anchor, commands, "lift", 1, None, drift=np.zeros(2)
        )
        _count(report, zero.diagnostics)
        report.update(
            zero_check=dict(
                ok=zero.ok,
                reason=zero.reason,
                endpoint_error=zero.diagnostics.get("endpoint_error"),
                vs_expert=inf(zero.u - self.U) if zero.ok else None,
                vs_reference=inf(zero.u - commands) if zero.ok else None,
                seconds=zero.diagnostics["seconds"],
            )
        )
        if not zero.ok:
            raise Failure("zero_check")

    def _finite(self, R, info, report):
        U = self.U.ravel()
        C, blk = self.C, self.blocks()
        rho = info["rho_lin"]
        if rho is None:
            raise Failure("capacity_unavailable")
        report.update(rho_lin=rho, capacity_ratio=rho / R, support_fits=bool(rho >= R))
        h = np.linalg.norm(blk.L, axis=1)
        drift = blk.drift_action
        pad = 1e-8 * max(C, 1.0)
        if inf(U) + pad <= C and np.max(np.abs(U + drift) + R * h) + pad <= C:
            report.update(design_radius=R)
            return self._original(report)
        if rho <= 1e-12:
            raise Failure("zero_capacity")
        if info["active"] and info["inward"] is not True:
            raise Failure("no_inward" if info["inward"] is False else "inward_unresolved")
        for j in range(9):
            radius = min(R, 0.9 * rho) * 2.0 ** (-j)
            # If no strictly padded displacement exists, keep the exact constraints.
            for safety in (pad, 0.0):
                rec = dict(design_radius=radius, safety=safety, ok=False)
                report["proposals"].append(rec)
                lo = np.maximum(-C, -C - drift + radius * h) + safety
                hi = np.minimum(C, C - drift - radius * h) - safety
                try:
                    initial, rec["qp"] = alg.box_qp(
                        blk.G, np.zeros(self.B), blk.J, np.zeros(2), U, lo, hi, self.options
                    )
                    rec["provisional"] = initial.tolist()
                    commands = self._repair(initial[:, None], rec, report)
                    if rec["nominal_change"] > 0.5:
                        raise Failure("reference_trust")
                    if rec["reserve_after"] is None or rec["reserve_after"] < 0.8 * radius:
                        raise Failure("reserve_after_repair")
                    rec.update(ok=True)
                    report.update(rec)
                    return commands
                except NUMERIC as err:
                    rec.update(reason=_reason(err), detail=alg.failure_detail(err))
                    if "qp" in rec:
                        break
        raise Failure("reference_exhausted")

    def _local(self, eps, mean, info, report):
        if np.any(self.drift):
            raise ValueError("local asymptotic study requires the model replay target")
        blk = self.blocks()
        active, _ = self._masks(1e-10)
        U = self.U.ravel()
        zeros = np.zeros(self.B)
        if not active.any():
            report.update(d=zeros.tolist(), n=zeros.tolist(), repair_over_eps2=0.0)
            return self._original(report)
        if info["inward"] is not True:
            raise Failure("no_inward" if info["inward"] is False else "inward_unresolved")
        signs = np.sign(U)
        h = np.maximum(0, alg.support(blk.L, signs, mean=mean))
        lo = np.where(active & (signs < 0), h, -np.inf)
        hi = np.where(active & (signs > 0), -h, np.inf)
        d, qp = alg.box_qp(blk.G, zeros, blk.J, np.zeros(2), zeros, lo, hi, self.options)
        n = np.asarray(info["n"])
        n = n / inf(n)
        buffer = eps**1.5 * n
        provisional = U + eps * d + buffer
        report.update(
            d=d.tolist(),
            n=n.tolist(),
            qp=qp,
            demand=h.tolist(),
            buffer_inf=inf(buffer),
            provisional=provisional.tolist(),
            first_order_cost=float(d @ blk.G @ d),
        )
        commands = self._repair(provisional[:, None], report, report)
        extra = self.C - np.abs(commands.ravel()) - eps * h
        report.update(
            repair_over_eps2=report["repair_inf"] / eps**2,
            first_order_error=inf((commands.ravel() - U) / eps - d),
            residual_slack=float(extra[active].min()),
        )
        if report["residual_slack"] <= 0:
            raise Failure("insufficient_buffer")
        return commands

    def _reference(self, R, local, mean):
        if not np.isfinite(R) or R <= 0:
            raise ValueError("positive support radius required")
        info = self.diagnostics()
        start = perf_counter()
        report = dict(
            ok=False,
            reason="unavailable",
            actions=None,
            radius=R,
            local=local,
            proposals=[],
            skipped=False,
            model_calls=0,
            derivative_calls=0,
        )
        try:
            if not info["ok"]:
                raise Failure(info["reason"])
            commands = (
                self._local(R, mean, info, report) if local else self._finite(R, info, report)
            )
            after = report.get("reserve_after")
            if after is not None:
                report.update(supported_fraction=min(1.0, after / R))
            self._zero_check(report, commands)
            report.update(ok=True, reason="ok")
        except NUMERIC as err:
            report.update(
                ok=False,
                reason=_reason(err),
                detail=alg.failure_detail(err),
                actions=None,
            )
        # LP diagnostics and the anchor linearization are shared with the
        # initial-direction study. Preserve both marginal and stand-alone cost.
        report["seconds"] = perf_counter() - start
        for field in ("seconds", *COUNTERS):
            report["total_" + field] = info[field] + report[field]
        return report

    def reference(self, R):
        """One finite design for the full group. R is fixed before sampling queries."""
        return self._reference(R, local=False, mean=None)

    def local_reference(self, eps, mean=None):
        """Asymptotic path-safe shift, with no operational fallback or radius reduction."""
        return self._reference(eps, local=True, mean=mean)

    def correct(self, query, method, reference=None, *, refinement=1, waypoint=None, step_tol=None):
        if method not in {
            "fixed",
            "lift",
            "direct",
            "constrained",
            "shared",
            "combined",
            "shared_direct",
        }:
            raise ValueError(method)
        if refinement < 1 or (step_tol is not None and step_tol <= 0):
            raise ValueError("invalid step control")
        q = checked(np.asarray(query, dtype=float))
        begin = perf_counter()
        branch = method
        commands = self.U
        logs = []
        if method in {"shared", "combined", "shared_direct"}:
            if not reference or not reference["ok"]:
                if method != "combined":
                    return Result(
                        False,
                        "reference_unavailable",
                        None,
                        dict(
                            seconds=perf_counter() - begin,
                            model_calls=0,
                            derivative_calls=0,
                            reference_reason=reference.get("reason") if reference else "missing",
                            method=method,
                            branch="unavailable",
                            min_slack=None,
                        ),
                        [],
                    )
                branch = "constrained_original"
            else:
                commands = np.asarray(reference["actions"])
                branch = "shared_direct" if method == "shared_direct" else "shared"
        mode = {
            "shared": "lift",
            "shared_direct": "direct",
            "constrained_original": "constrained",
        }.get(branch, branch)
        path = [q]
        if waypoint is not None:
            if np.any(self.drift) or mode != "lift" or method == "combined":
                raise ValueError("waypoint only defined for smooth replay-target transport")
            path.insert(0, np.asarray(waypoint))
        source = self.anchor
        for dest in path:
            result = _attempt(self, source, dest, commands, mode, refinement, step_tol)
            logs.append(result.diagnostics)
            if not result.ok:
                break
            source, commands = dest, result.u
        if method == "combined" and branch == "shared" and result.reason == "bounds":
            branch = "constrained_shared"
            result = _attempt(self, self.anchor, q, commands, "constrained", refinement, step_tol)
            logs.append(result.diagnostics)
        details = result.diagnostics
        for previous in logs[:-1]:
            _count(details, previous)
        if len(logs) > 1:
            for key in ("accepted_steps", "rejected_steps", "repairs"):
                details[key] = sum(
                    log.get(
                        key,
                        sum(t.get("repairs", 0) for t in log.get("trace", []))
                        if key == "repairs"
                        else 0,
                    )
                    for log in logs
                )
        if waypoint is not None:
            details["min_slack"] = min(log["min_slack"] for log in logs)
        details.update(
            branch=branch, method=method, prior_attempts=logs[:-1], seconds=perf_counter() - begin
        )
        return result
