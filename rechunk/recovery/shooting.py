"""Box-constrained endpoint shooting for Markov dynamics."""

from time import perf_counter

import numpy as np
from scipy.optimize import lsq_linear

from ..geometry.linear import Failure, checked, inf
from ..geometry.solver import Result
from .transport import sensitivities


def _endpoint_jacobian(dyn, states, commands):
    """Derivative of the scaled final state w.r.t. flattened u / limit."""
    A, B = dyn.jac(states[:-1], commands)
    physical = sensitivities(A, B)[-1, :, len(dyn.scale) :]
    return checked(physical / dyn.scale[:, None] * dyn.limit)


def _trial(v, residual, jac, damping, *, roundoff_log=None):
    """Minimize ||J d + r||² + damping ||d||² subject to -1 <= v + d <= 1."""
    lo, hi = -1.0 - v.ravel(), 1.0 - v.ravel()
    # BVLS solves augmented least-squares problems on the free variables.
    # No normal equations or post-hoc clipping of an unconstrained LM step.
    result = lsq_linear(
        np.vstack((jac, np.sqrt(damping) * np.eye(v.size))),
        np.concatenate((-residual, np.zeros(v.size))),
        bounds=(lo, hi),
        method="bvls",
        tol=1e-12,
    )
    if not result.success:
        raise Failure("linear_solve", status=result.status)
    step = checked(result.x)
    trial = v.ravel() + step
    # Assign active components exactly, avoiding roundoff in v + (1 - v).
    trial[step == lo] = -1.0
    trial[step == hi] = 1.0
    if roundoff_log is not None:
        # BVLS can mark a face active while interpolation leaves its value
        # one or two ulps outside. Only restore the solver-selected face.
        # A free component, wrong face or larger violation still fails.
        outside = np.abs(trial) > 1
        if outside.any():
            faces = result.active_mask[outside]
            excess = inf(trial[outside] - faces)
            if not np.all(np.abs(faces) == 1) or excess > 4 * np.finfo(float).eps:
                raise Failure("bounds", max_violation=inf(trial) - 1)
            trial[outside] = faces
            roundoff_log["components"] += int(outside.sum())
            roundoff_log["max_excess"] = max(excess, roundoff_log["max_excess"])
    if inf(trial) > 1.0:
        raise Failure("bounds")
    return trial.reshape(v.shape)


def _attempt(dyn, query, target, initial, lm_steps, endpoint_tol, log, *, step_at=None):
    def evaluate(u):
        if inf(u) > dyn.limit:
            raise Failure("bounds")
        # Count even partially completed rollouts on numerical failure.
        states = np.empty((len(u) + 1, len(query)))
        states[0] = query
        for t, command in enumerate(u):
            log["model_calls"] += 1
            states[t + 1] = checked(
                dyn.step(states[t], command) if step_at is None else step_at(t, states[t], command)
            )
        # Match MarkovSystem.validate, including the unwrapped angle.
        residual = checked(states[-1] / dyn.scale - target / dyn.scale)
        return states, residual

    commands = initial
    states, residual = evaluate(commands)
    log["initial_error"] = log["endpoint_error"] = inf(residual)
    if log["endpoint_error"] <= endpoint_tol:
        return commands

    damping = 1e-3
    jac = None
    for _ in range(lm_steps):
        log["iterations"] += 1
        if jac is None:
            log["derivative_calls"] += len(commands)
            jac = _endpoint_jacobian(dyn, states, commands)
        trial = (
            _trial(
                commands / dyn.limit,
                residual,
                jac,
                damping,
                roundoff_log=log.get("active_roundoff"),
            )
            * dyn.limit
        )
        if np.array_equal(trial, commands):
            raise Failure("stalled")
        path, r = evaluate(trial)
        error = inf(r)
        if error <= endpoint_tol or checked(r @ r) < checked(residual @ residual):
            log["accepted_steps"] += 1
            log["endpoint_error"] = error
            if error <= endpoint_tol:
                return trial
            commands, states, residual = trial, path, r
            jac = None
            damping = max(1e-15, damping / 10)
        else:
            damping = min(1e15, damping * 10)
    raise Failure("lm_steps")


def shoot(
    dyn,
    query,
    target,
    commands,
    *,
    key,
    restarts,
    lm_steps,
    endpoint_tol,
    action_dim=2,
    resolve_active_roundoff=False,
    step_at=None,
    restart_width=None,
):
    """Return the first bounded chunk meeting the model endpoint tolerance.

    Inputs and the returned actions are in physical units. Each restart gets
    up to lm_steps trial steps, including rejected trials. Start with the
    expert, then zero, then independent uniform commands from the proposal's
    shared seed. Failures are local to a restart. No suffix, simulator,
    support or policy information participates in restart selection.
    Panda opts into resolving BVLS active-face roundoff. The default keeps
    the original planar pushing restart behavior.

    With a fixed channel, step_at(t, state, command) replays the exogenous
    schedule at each trial. The Jacobian must use that same schedule.
    Draw uniform restarts at the parent width before retaining the leading
    free controls so a trailing fixed channel preserves the paired draws.
    """
    begin = perf_counter()
    query, target, commands = (np.asarray(x, dtype=np.float64) for x in (query, target, commands))
    if (
        query.ndim != 1
        or not query.size
        or query.shape != target.shape
        or query.shape != dyn.scale.shape
    ):
        raise ValueError("Expected full query and target states matching dyn.scale")
    if type(action_dim) is not int or action_dim <= 0:
        raise ValueError("Expected a positive integer action_dim")
    if restart_width is None:
        restart_width = action_dim
    if type(restart_width) is not int or restart_width < action_dim:
        raise ValueError("Restart width must cover every free command channel")
    if type(resolve_active_roundoff) is not bool:
        raise ValueError("Expected a Boolean resolve_active_roundoff")
    if commands.ndim != 2 or not len(commands) or commands.shape[1] != action_dim:
        raise ValueError(f"Expected a nonempty (B, {action_dim}) expert block")
    if not np.all(np.isfinite(dyn.scale) & (dyn.scale > 0)) or not 0 < dyn.limit < np.inf:
        raise ValueError("Expected positive finite scales and action limit")
    if not all(np.isfinite(x).all() for x in (query, target, commands)):
        raise ValueError("Expected finite states and expert commands")
    if inf(commands) > dyn.limit:
        raise ValueError("Expert commands exceed the action limit")
    if not all(type(n) is int and n > 0 for n in (restarts, lm_steps)):
        raise ValueError("Expected positive integer restarts and lm_steps")
    if not 0 < endpoint_tol < np.inf:
        raise ValueError("Expected a positive finite endpoint_tol")
    if type(key) is not int or key < 0:
        raise ValueError("Expected a nonnegative integer proposal seed")

    rng = np.random.default_rng(key)
    attempts = []
    selected = None
    actions = None
    for index in range(restarts):
        if index == 0:
            name, initial = "expert", commands.copy()
        elif index == 1:
            name, initial = "zero", np.zeros_like(commands)
        else:
            draw = rng.uniform(-dyn.limit, dyn.limit, (len(commands), restart_width))
            name, initial = "uniform", draw[:, :action_dim]
        log = dict(
            restart=index,
            initialization=name,
            model_calls=0,
            derivative_calls=0,
            iterations=0,
            accepted_steps=0,
            endpoint_error=None,
        )
        if resolve_active_roundoff:
            log["active_roundoff"] = dict(components=0, max_excess=0.0)
        attempts.append(log)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                actions = _attempt(
                    dyn, query, target, initial, lm_steps, endpoint_tol, log, step_at=step_at
                )
        except (Failure, FloatingPointError, np.linalg.LinAlgError) as err:
            log["reason"] = err.reason if isinstance(err, Failure) else type(err).__name__
            log["detail"] = err.details if isinstance(err, Failure) else str(err)
        else:
            log["reason"] = "ok"
            selected = index
            break
    diagnostics = dict(
        method="shooting",
        key=key,
        restarts_attempted=len(attempts),
        restart_log=attempts,
        selected_restart=selected,
        endpoint_error=attempts[selected]["endpoint_error"] if selected is not None else None,
        seconds=perf_counter() - begin,
    )
    for cost in ("model_calls", "derivative_calls", "iterations", "accepted_steps"):
        diagnostics[cost] = sum(a[cost] for a in attempts)
    reason = "ok" if selected is not None else "no_convergence"
    return Result(actions is not None, reason, actions, diagnostics, [])
