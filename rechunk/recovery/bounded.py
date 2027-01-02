"""Bounded continuation in normalized step-major command coordinates.

The solver chart is v = U / dyn.limit. The physical cap C can differ
from this fixed unit in pendulum studies. Jacobians and box QPs operate
on flattened commands, dynamics and projection use shape (B, action_dim).
"""

from dataclasses import replace
from time import perf_counter

import numpy as np

from ..geometry.box import box_qp, dual_check, failure_detail
from ..geometry.continuation import continuation
from ..geometry.linear import Failure, inf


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
        z = sys.linearize(h, v.reshape(sys.expert.shape))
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
                return v.reshape(sys.expert.shape)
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
    return set(
        np.flatnonzero(sys.C / sys.dyn.limit - np.abs(x.ravel()) <= sys.options.active_tol).tolist()
    )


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
        entries=sorted(new - old),
        releases=sorted(old - new),
        slack=sys.C - sys.dyn.limit * inf(proj),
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
                    sys.log.update(
                        last_accepted_s=s, last_accepted_actions=(v * sys.dyn.limit).tolist()
                    )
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


def _path_diagnostics(sys, bounded):
    """Count accepted mesh nodes only, including the two retained half steps."""
    log = sys.log
    slack = sys.C - sys.dyn.limit * inf(sys.expert)
    faces = _faces(sys, sys.expert)
    if not bounded:
        log.update(entries=0, releases=0, repairs=0)
    rejected = {}
    maxima = {}
    accepted = 0
    for trial in log["trace"]:
        if not trial["accepted"]:
            reason = trial.get("reason")
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
            continue
        if bounded:
            accepted += 1
            if "bounded_progress" in log and accepted in (128, 512):
                # One accepted step retains both half steps. The cap applies
                # at the common end of the pair, before attempting another.
                log["bounded_progress"][str(accepted)] = float(trial["end"])
            for part in (trial["first"], trial["second"]):
                slack = min(slack, part["slack"])
                # The downstream journal omits large per-trial traces. Retain
                # the largest certificate errors on the accepted mesh.
                for stage, record, field in (
                    ("predictor", part["predictor"], "equality"),
                    ("projection", part, "after_repair"),
                ):
                    for key in (field, "stationarity", "complementarity", "dual_violation"):
                        name = f"{stage}_{key}"
                        maxima[name] = max(maxima.get(name, 0.0), record[key])
        else:
            slack = min(slack, trial["slack"])
            new = set(trial["end_faces"])
            log["entries"] += len(new - faces)
            log["releases"] += len(faces - new)
            log["repairs"] += trial["repairs"]
            faces = new
    log["min_slack"] = slack
    if bounded:
        log["bounded_max_residuals"] = maxima
    return rejected


def _attempt(sys, begin, *, bounded):
    """Keep distinct counters per path, charging setup to the first attempt."""
    log = sys.log
    calls = ("model_calls", "derivative_calls")
    before = {k: log[k] if bounded else 0 for k in calls}
    reason, detail = "ok", None
    try:
        v = constrained(sys) if bounded else continuation(sys, None)
        log["active_bounds"] = len(_faces(sys, v))
        return v
    except (Failure, FloatingPointError, np.linalg.LinAlgError) as err:
        reason = err.reason if isinstance(err, Failure) else type(err).__name__
        detail = failure_detail(err)
        if bounded:
            log["bounded_failure"] = reason
        raise
    finally:
        if not bounded:
            log["smooth_reason"] = reason
        rejected = _path_diagnostics(sys, bounded)
        counters = (
            "accepted_steps",
            "rejected_steps",
            "repairs",
            "entries",
            "releases",
            "min_slack",
        )
        log["attempts"].append(
            dict(
                stage="bounded" if bounded else "smooth",
                reason=reason,
                detail=detail,
                seconds=perf_counter() - begin,
                rejection_counts=rejected,
                **{k: log[k] - before[k] for k in calls},
                **{k: log[k] for k in counters},
            )
        )


def constrained_patch(sys, begin, *, bounded_max_steps=None):
    """Use ordinary PATCH until a terminal bound rejection warrants a restart.

    Only a final RK trial rejected for a box violation qualifies. Earlier
    rejected stages can occur even for entirely feasible smooth solutions.
    The second attempt starts at the same expert and uses the same prefix,
    rank convention, metric and terminal target. Its numerical integrator
    changes to step doubling with box-constrained prediction and projection.
    A budget override applies only to the second attempt. When requested,
    bounded_progress maps reached step counts "128" and "512" to their s.
    """
    log = sys.log
    original = sys.options
    retry = original
    if bounded_max_steps is not None:
        retry = replace(original, max_steps=bounded_max_steps)
        log.update(bounded_max_steps=bounded_max_steps, bounded_progress={})
    log.update(
        bounded_attempted=False,
        bounded_failure=None,
        active_bounds=None,
        active_tol=sys.options.active_tol,
        v_scale=sys.dyn.limit,
        attempts=[],
    )
    try:
        return _attempt(sys, begin, bounded=False)
    except Failure as err:
        trace = log["trace"]
        if err.reason != "bounds" or not trace or trace[-1].get("reason") != "bounds":
            raise
    log["bounded_attempted"] = True
    sys.options = retry
    try:
        return _attempt(sys, perf_counter(), bounded=True)
    finally:
        sys.options = original
