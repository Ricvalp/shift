"""Privileged Panda teachers in the simulator's common local state chart.

A proposal changes the commands of the prefix. The block starts from the
resulting state. Every method targets the complete demonstrated endpoint
including servo targets and the solver warm start, using the same simulator.
"""

from dataclasses import asdict
from time import perf_counter

import numpy as np

from rechunk.geometry.box import failure_detail
from rechunk.geometry.continuation import continuation
from rechunk.geometry.linear import Failure, checked, inf
from rechunk.geometry.options import Options
from rechunk.geometry.solver import Result
from rechunk.io import digest
from rechunk.recovery.bounded import constrained_patch
from rechunk.recovery.shooting import shoot
from rechunk.recovery.transport import BoundedSystem, projection

from .fixed_dynamics import ScheduledArm


def defaults():
    """JSON-ready numerical settings shared across proposals and methods."""
    solver = Options(
        max_step=0.25, rtol=1e-4, atol=1e-6, max_steps=128, max_retries=8, direct_maxiter=100
    )
    return dict(solver=asdict(solver), bounded_max_steps=512, restarts=8, lm_steps=50)


def _reuse(ordinary, problem_id, begin):
    """Share a completed smooth branch. Charge its work to both comparisons."""
    log = ordinary.diagnostics.copy()
    if (
        log.get("method") != "lift"
        or log.get("problem_id") != problem_id
        or log.get("outcome_id") != digest((ordinary.ok, ordinary.reason, ordinary.u))
    ):
        raise ValueError("Expected the ordinary PATCH result for this proposal and solver")
    if ordinary.reason == "bounds":
        # Let the shared implementation apply its precise terminal-trial
        # eligibility rule and preserve rank continuity across the restart.
        return None
    log.update(
        method="constrained",
        reused_lift=True,
        bounded_attempted=False,
        smooth_reason=ordinary.reason,
        incremental_model_calls=0,
        incremental_derivative_calls=0,
        incremental_seconds=perf_counter() - begin,
    )
    actions = np.array(ordinary.u, dtype=np.float64, copy=True) if ordinary.ok else None
    return Result(ordinary.ok, ordinary.reason, actions, log, [])


def _candidate(system, query, method, key, cfg, begin):
    log = system.log
    if method == "lift":
        return continuation(system, None)
    if method == "constrained":
        return constrained_patch(system, begin, bounded_max_steps=cfg["bounded_max_steps"])
    if method == "direct":
        return projection(system)
    result = shoot(
        system.dyn,
        query,
        system.target * system.dyn.scale,
        system.expert,
        action_dim=system.a,
        step_at=system.dyn.step_at if isinstance(system.dyn, ScheduledArm) else None,
        restart_width=8,
        resolve_active_roundoff=True,
        key=key,
        restarts=cfg["restarts"],
        lm_steps=cfg["lm_steps"],
        endpoint_tol=system.options.endpoint_tol,
    )
    work = result.diagnostics.copy()
    for field in ("model_calls", "derivative_calls"):
        log[field] += work.pop(field)
    log.update(work)
    if not result.ok:
        raise Failure(result.reason)
    return result.u


def solve(
    dyn, x0, expert_prefix, proposal_prefix, expert_chunk, method, key, cfg, *, ordinary=None
):
    """Return one Result, retaining numerical failures as rejected proposals.

    All bounds apply to normalized target increments. No failed action is
    clipped or returned as training data. An optional ordinary PATCH result
    is reusable only for constrained PATCH on this identical problem.
    """
    return _solve(
        dyn,
        x0,
        expert_prefix,
        proposal_prefix,
        expert_chunk,
        method,
        key,
        cfg,
        ordinary=ordinary,
        fixed_gripper=False,
    )


def solve_fixed(
    dyn, x0, expert_prefix, proposal_prefix, expert_chunk, method, key, cfg, *, ordinary=None
):
    """Solve over the seven arm channels with the demonstrated gripper schedule.

    All arguments and successful actions have the original eight channels.
    The caller must rebuild the proposal prefix with the demonstrated finger
    commands before computing the native handoff and invoking this solver.
    """
    return _solve(
        dyn,
        x0,
        expert_prefix,
        proposal_prefix,
        expert_chunk,
        method,
        key,
        cfg,
        ordinary=ordinary,
        fixed_gripper=True,
    )


def _solve(
    dyn,
    x0,
    expert_prefix,
    proposal_prefix,
    expert_chunk,
    method,
    key,
    cfg,
    *,
    ordinary,
    fixed_gripper,
):
    begin = perf_counter()
    if method not in {"lift", "constrained", "direct", "shooting"}:
        raise ValueError(f"Unknown Panda teacher {method!r}")
    if type(key) is not int or key < 0:
        raise ValueError("Expected a nonnegative proposal seed")
    opt = Options(**cfg["solver"])
    x0, p0, p1, expert = (
        np.asarray(z, dtype=np.float64) for z in (x0, expert_prefix, proposal_prefix, expert_chunk)
    )
    if dyn.limit != 1.0 or x0.shape != (53,) or dyn.scale.shape != x0.shape:
        raise ValueError("Expected Panda dynamics with 53 local coordinates and unit action bound")
    if not np.isfinite(x0).all() or not np.all(np.isfinite(dyn.scale) & (dyn.scale > 0)):
        raise ValueError("Expected a finite initial state and positive finite scales")
    if p0.shape != p1.shape or any(
        u.ndim != 2 or not len(u) or u.shape[1] != 8 for u in (p0, expert)
    ):
        raise ValueError("Expected matching (K,8) prefixes and a (B,8) expert block")
    if not all(np.all(np.abs(u) <= 1) for u in (p0, p1, expert)):
        raise ValueError("Expected finite normalized commands in [-1,1]")
    chart = (
        type(dyn).__qualname__,
        dyn.scale,
        getattr(dyn, "ref", None),
        getattr(dyn, "bounds", None),
    )
    identity = (x0, p0, p1, expert, chart, cfg["solver"])
    problem_id = digest(("fixed_gripper", identity) if fixed_gripper else identity)
    prefix_dyn = dyn
    if fixed_gripper:
        if not np.array_equal(p0[:, 7], p1[:, 7]):
            raise ValueError("Fixed-gripper proposals must replay the expert finger commands")
        # Restrict the optimization variables before any Jacobians, ranks
        # or trust regions are formed. The dropped action coordinates are
        # constant over the entire homotopy, so contribute zero to both the
        # rollout displacement and its derivatives.
        prefix_dyn = ScheduledArm(dyn, p0[:, 7])
        dyn = ScheduledArm(dyn, expert[:, 7])
        p0, p1, expert = p0[:, :7], p1[:, :7], expert[:, :7]
    if ordinary is not None:
        if method != "constrained":
            raise ValueError("Only constrained PATCH can share an ordinary lift")
        reused = _reuse(ordinary, problem_id, begin)
        if reused is not None:
            return reused

    log = dict(model_calls=0, derivative_calls=0)
    actions = None
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            log["model_calls"] += len(p0)
            anchor = checked(prefix_dyn.path(x0, p0))[-1]
            log["model_calls"] += len(p1)
            query = checked(prefix_dyn.path(x0, p1))[-1]
            # The two prefix states were computed here, so no additional
            # prefix replay is needed to verify external states. Charge the
            # anchor rollout even if the simulator rejects its chart.
            log["model_calls"] += len(expert)
            system = BoundedSystem(
                dyn, anchor, query, expert, None, method, opt, prefix_dyn=prefix_dyn
            )
            system.source = (x0, p0, p1)
            system.log["model_calls"] = log["model_calls"]
            log = system.log
            _, end = system.values((1.0, query), expert)
            delta = checked(end - system.target)
            log.update(
                initial_error=inf(delta),
                predicted_miss=float(checked(np.linalg.norm(delta))),
                eligible=inf(delta) > opt.endpoint_tol,
                bounded_attempted=False,
            )
            if not log["eligible"]:
                raise Failure("no_drift")
            v = _candidate(system, query, method, key, cfg, begin)
            # Replay independently of derivative paths, rank selection, and
            # optimizer exit codes. Include every row of the terminal state.
            system.require_bounds(v)
            psi, end = system.values((1.0, query), v)
            delta = checked(end - system.target)
            log.update(
                endpoint_error=inf(delta),
                predicted_end_error=float(checked(np.linalg.norm(delta))),
                objective=float(checked(0.5 * np.sum((psi - system.anchor) ** 2))),
                active_bounds=int(np.sum(1 - np.abs(v) <= opt.active_tol)),
            )
            if log["endpoint_error"] > opt.endpoint_tol:
                raise Failure("endpoint")
            if log["predicted_end_error"] >= log["predicted_miss"] - 1e-10:
                raise Failure("no_improvement")
            actions, reason = (dyn.expand(v) if fixed_gripper else v.copy()), "ok"
    except (Failure, FloatingPointError, np.linalg.LinAlgError) as err:
        reason = err.reason if isinstance(err, Failure) else type(err).__name__
        log["detail"] = failure_detail(err)
        if isinstance(log["detail"], dict) and "rank" in log["detail"]:
            # An ambiguous first factorization can fail before populating log.
            for field in ("rank", "spectrum", "condition", "nullity", "rank_cutoff"):
                if field in log["detail"]:
                    log.setdefault(field, log["detail"][field])

    ok = actions is not None
    trace = log.pop("trace", [])
    if fixed_gripper:
        rejected = next((r for r in trace if r.get("reason") and not r["accepted"]), None)
        if rejected is not None:
            rejected = {
                k: rejected[k]
                for k in (
                    "s",
                    "end",
                    "reason",
                    "detail",
                    "local_error",
                    "embedded_error",
                    "linear_residual",
                    "rank",
                    "rank_cutoff",
                    "spectrum",
                )
                if k in rejected
            }
        log.update(fixed_gripper=True, free_channels=7, first_rejected_step=rejected)
    log.setdefault("eligible", False)
    log.setdefault("endpoint_error", None)
    log.setdefault("bounded_attempted", False)
    if method == "lift":
        log["smooth_reason"] = reason
    elapsed = perf_counter() - begin
    log.update(
        method=method,
        problem_id=problem_id,
        outcome_id=digest((ok, reason, actions)),
        reused_lift=False,
        seconds=elapsed,
        incremental_seconds=elapsed,
        incremental_model_calls=log["model_calls"],
        incremental_derivative_calls=log["derivative_calls"],
    )
    return Result(ok, reason, actions, log, [])
