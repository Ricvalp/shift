"""Embedded Bogacki–Shampine continuation with separate nonlinear projection."""

import numpy as np

from .linear import Failure, checked, inf


def velocity(sys, s, u):
    sys.require_bounds(u)
    h, dh = sys.ad.prefix(s, tangent=True)
    z = sys.ad.linearize(h, u, dh)
    factor = sys.factor(z)
    mixed = None if sys.method == "fixed" else z.mixed
    return sys.direction(z, factor, -z.dh_end, mixed), h, z, factor


def repair(sys, h, predicted, z, factor, scale, record):
    """Minimum metric Newton steps at fixed source, with descent and trust limits."""
    opt = sys.options
    u = predicted.copy()
    residual = sys.target - z.end
    record.update(
        before_repair=inf(residual), repair_distance=0.0, repair_scaled=0.0, backtracks=0, repairs=0
    )
    for it in range(opt.max_repairs + 1):
        err = inf(residual)
        record["after_repair"] = err
        if err <= 0.1 * opt.endpoint_tol:
            return u
        if it == opt.max_repairs:
            raise Failure("repair", detail="iteration limit")
        if it:
            z = sys.ad.linearize(h, u)
            factor = sys.factor(z)
            residual = sys.target - z.end
        delta = sys.direction(z, factor, residual)
        merit = inf(residual)
        for k in range(opt.max_backtracks + 1):
            alpha = 2.0 ** (-k)
            trial = u + alpha * delta
            try:
                sys.require_bounds(trial)
            except Failure as exc:
                if exc.reason != "bounds" or k == opt.max_backtracks:
                    raise
                continue
            _, end = sys.ad.values(h, trial)
            r = sys.target - end
            if inf(r) <= (1.0 - 1e-4 * alpha) * merit:
                record["repair_distance"] += inf(trial - u)
                record["repair_scaled"] += inf((trial - u) / scale)
                record["repairs"] += 1
                record["backtracks"] += k
                if (
                    record["repair_distance"] > opt.repair_limit
                    or record["repair_scaled"] > opt.repair_scaled_limit
                    or sys.log["projection_path"] + record["repair_distance"]
                    > opt.repair_path_limit
                ):
                    raise Failure("repair", detail="large projection")
                u, residual = trial, r
                break
        else:
            raise Failure("repair", detail="line search exhausted")
    raise AssertionError("unreachable")


def trial_step(sys, s, end, u, first, record):
    step = end - s
    second, *_ = velocity(sys, s + step / 2, u + step * first / 2)
    third, *_ = velocity(sys, s + 3 * step / 4, u + 3 * step * second / 4)
    predicted = u + step * (2 * first + 3 * second + 4 * third) / 9
    fourth, h, z, factor = velocity(sys, end, predicted)
    # Third order minus embedded second order. Evaluate the difference directly.
    local = step * (-5 * first + 6 * second + 8 * third - 9 * fourth) / 72
    opt = sys.options
    scale = opt.atol + opt.rtol * np.maximum(np.abs(u), np.abs(predicted))
    error = inf(local / scale)
    record.update(local_error=inf(local), embedded_error=error)
    if error > 1:
        raise Failure("integration", detail="embedded error")
    repaired = repair(sys, h, predicted, z, factor, scale, record)
    if record["repairs"]:
        sys.factor(sys.ad.linearize(h, repaired))
    record.update(rank=sys.log["rank"], spectrum=sys.log["spectrum"])
    # Bogacki–Shampine is FSAL. A projection moves the endpoint away from
    # the fourth predictor, so its slope cannot then be reused.
    return repaired, fourth if not record["repairs"] else None


def continuation(sys, grid):
    opt = sys.options
    u = sys.expert.copy()
    s = 0.0
    size = opt.max_step
    first = None
    sys.log.update(trace=[], projection_path=0.0, accepted_steps=0, rejected_steps=0)
    sys.validate(s, u, save=grid is not None)
    for stop in grid[1:] if grid is not None else (1.0,):
        while s < stop:
            if sys.log["accepted_steps"] >= opt.max_steps:
                raise Failure("integration", detail="accepted step limit", s=s)
            if first is None:
                first, *_ = velocity(sys, s, u)
            for attempt in range(opt.max_retries + 1):
                # Land exactly on each requested output point, including 1.
                end = stop if stop - s <= size * (1 + 1e-13) else s + size
                step = end - s
                if step <= 0 or (step < opt.min_step and end != stop):
                    raise Failure("integration", detail="minimum step", s=s)
                record = dict(s=s, end=end, accepted=False)
                sys.log["trace"].append(record)
                try:
                    candidate, next_first = trial_step(sys, s, end, u, first, record)
                except Failure as exc:
                    record.update(reason=exc.reason, **exc.details)
                    sys.log["rejected_steps"] += 1
                    size = step * 0.5
                    if size < opt.min_step or attempt == opt.max_retries:
                        raise Failure(
                            exc.reason, detail="retry limit or minimum step", s=s
                        ) from exc
                    continue
                u = checked(candidate)
                first = next_first
                s = end
                record["accepted"] = True
                sys.log["accepted_steps"] += 1
                sys.log["projection_path"] += record["repair_distance"]
                coefficient = 0.9 / max(record["embedded_error"], 1e-12) ** (1 / 3)
                size = min(opt.max_step, step * min(2, max(0.5, coefficient)))
                break
        sys.validate(s, u, save=grid is not None)
    return u
