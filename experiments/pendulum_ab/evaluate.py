"""One paired solver trial. Keep physical scoring downstream of the model-only decision."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from experiments.boundary.methods import NUMERIC, Window
from rechunk.geometry.linear import Failure
from rechunk.geometry.options import Options
from rechunk.recovery import pendulum as plant
from rechunk.recovery import swing, transport

from .design import TARGETS


def _counted(model, stats):
    """Count one-state forward and Jacobian evaluations, including batched shooting."""

    def count(fn, key):
        def measured(x, u):
            stats[key] += int(np.prod(np.broadcast_shapes(x.shape[:-1], u.shape[:-1])))
            return fn(x, u)

        return measured

    return replace(
        model, step=count(model.step, "model_calls"), jac=count(model.jac, "derivative_calls")
    )


def _error(exc):
    return exc.reason if isinstance(exc, Failure) else type(exc).__name__


def _solve(method, model, x, u, q, goal, protocol, cfg, start, eps, info):
    if method == "unchanged":
        return [u]
    if method == "shooting":
        actions, iterations = swing.shooting(model, q, u, goal, cfg, start)
        info["iterations"] = iterations
        return actions
    options = Options(**cfg["solver"])
    # The replay goal is fixed at the undisplaced anchor. None requests zero
    # drift in the continuation system, including for the endpoint ball.
    target = goal if protocol == "recorded" else None
    if method in ("constrained", "tube"):
        window = Window(model, x[0], u, target=target, S=3.0, options=options)
        if method == "tube":
            from . import tube

            result = tube.correct(window, q, eps)
        else:
            result = window.correct(q, "constrained")
    else:
        # MarkovSystem uses the round-tripped commands for its nominal.
        # Account for any roundoff on non-representable torque inputs.
        if target is None and not np.array_equal(u / model.limit * model.limit, u):
            target = goal
        result = transport.correct(model, x[0], q, u, method, target=target, options=options)
    info["solver_reason"] = result.reason
    for field in (
        "accepted_steps",
        "rejected_steps",
        "repairs",
        "tube_qps",
        "rank",
        "max_tangent_residual",
        "max_kkt_residual",
        "condition",
        "endpoint_error",
        "failed_s",
        "last_accepted_s",
        "tube_contacts",
        "max_tube_error",
        "projection_path",
    ):
        value = result.diagnostics.get(field)
        if isinstance(value, (int, float, np.number)) and np.isfinite(value):
            info[field] = value
    if not result.ok and "detail" in result.diagnostics:
        info["detail"] = str(result.diagnostics["detail"])
    return [result.u if result.ok else None]


def gate(model, q, actions, goal, recorded, eps, envelope):
    """Apply the unchanged speed and task tolerance checks against the assigned model target."""
    if not np.isfinite(actions).all() or abs(actions).max() > model.limit:
        return dict(model_valid=False, reason="bounds")
    pred = model.path(q, actions)
    miss = float(model.distance(pred[-1], goal))
    speed = float(abs(pred[:, 1]).max())
    recorded_miss = float(model.distance(pred[-1], recorded))
    if not np.isfinite([miss, speed, recorded_miss]).all():
        raise FloatingPointError("Nonfinite model audit")
    reason = "model_envelope" if speed > envelope else "model_miss" if miss > eps else "ok"
    return dict(
        model_valid=reason == "ok",
        reason=reason,
        model_miss=miss,
        predicted_endpoint=pred[-1],
        recorded_miss=recorded_miss,
        model_max_speed=speed,
        actions=actions,
    )


def _propose(meta, model, x, u, q, goal, bank, cfg):
    method = meta["method"]
    n = cfg["restarts"] if method == "shooting" else 1
    info = dict(meta, model_calls=0, derivative_calls=0, solver_reason="ok")
    counted = _counted(model, info)
    before = perf_counter()
    try:
        vs = _solve(
            method,
            counted,
            x,
            u,
            q,
            goal,
            meta["target"],
            cfg,
            meta["start"],
            bank["epsilon"],
            info,
        )
    except NUMERIC as exc:
        info.update(solver_reason=_error(exc), numerical_error=str(exc))
        vs = [None] * n
    if len(vs) != n:
        raise ValueError(f"Incorrect number of {method} proposals")
    attempts = []
    for j, v in enumerate(vs):
        if v is None:
            decision = dict(model_valid=False, reason=info["solver_reason"])
        else:
            if v.shape != u.shape:
                raise ValueError("Invalid candidate command shape")
            try:
                decision = gate(counted, q, v, goal, x[-1], bank["epsilon"], bank["envelope"])
                if "predicted_endpoint" in decision and "replay" in meta:
                    decision["replay_miss"] = float(
                        model.distance(decision["predicted_endpoint"], meta["replay"])
                    )
            except NUMERIC as exc:
                decision = dict(model_valid=False, reason=_error(exc), numerical_error=str(exc))
        attempts.append(dict(restart=j, **decision))
    info["seconds"] = perf_counter() - before
    pick = next((r for r in attempts if r["model_valid"]), None)
    if pick is None:
        reason = attempts[0]["reason"] if len({r["reason"] for r in attempts}) == 1 else "mixed"
        return dict(info, accepted=False, restart=None, reason=reason, attempts=attempts)
    return dict(info, accepted=True, restart=pick["restart"], reason="ok", attempts=attempts)


def physical(truth, q, actions, predicted, x, unchanged, bank, handoff):
    """Both independent integrators always use the physical recorded endpoint."""
    actual = truth.path(q, actions)
    refined = plant.refined(q, actions)
    end = float(truth.distance(actual[-1], x[-1]))
    other = float(truth.distance(refined[-1], x[-1]))
    speed = float(max(abs(actual[:, 1]).max(), abs(refined[:, 1]).max()))
    discrepancy = float(truth.distance(actual[-1], predicted))
    if not np.isfinite([end, other, speed, discrepancy]).all():
        raise FloatingPointError("Nonfinite physical audit")
    inside = speed <= bank["envelope"]
    result = dict(
        valid=inside and max(end, other) <= bank["epsilon"],
        end_error=end,
        refined_miss=other,
        max_speed=speed,
        envelope_ok=inside,
        end_prediction_error=discrepancy,
        winding_change=int(np.rint((actual[-1, 0] - x[-1, 0]) / (2 * np.pi))),
    )
    for label, h in (("handoff", handoff), ("end", -1)):
        miss = truth.distance(actual[h], x[h])
        result[f"{label}_benefit"] = float(truth.distance(unchanged[h], x[h]) - miss)
    return result


def evaluate(start, bank, data, model, cfg, methods):
    truth = transport.dynamics(plant)
    i, t = start["episode"], start["time"]
    q = np.asarray(start["query"])
    rows = []
    for h in cfg["horizons"]:
        x = data["x"][i, t : t + h + 1]
        u = data["u"][i, t : t + h]
        common = dict(
            start=start["start"],
            anchor=start["anchor"],
            radius=start["radius"],
            episode_id=start["episode_id"],
            time=t,
            horizon=h,
            recorded=x[-1],
        )
        try:
            replay = model.path(x[0], u)[-1]
            common.update(replay=replay, expert_model_miss=float(model.distance(replay, x[-1])))
        except NUMERIC as exc:
            replay = None
            common.update(replay_failure=_error(exc))
        proposals = []
        for target in TARGETS:
            goal = x[-1] if target == "recorded" else replay
            for method in methods:
                meta = dict(common, method=method, target=target)
                if goal is None:
                    n = cfg["restarts"] if method == "shooting" else 1
                    proposals.append(
                        dict(
                            meta,
                            accepted=False,
                            reason="anchor_failure",
                            solver_reason="anchor_failure",
                            restart=None,
                            seconds=0.0,
                            model_calls=0,
                            derivative_calls=0,
                            attempts=[
                                dict(restart=j, model_valid=False, reason="anchor_failure")
                                for j in range(n)
                            ],
                        )
                    )
                else:
                    proposals.append(_propose(meta, model, x, u, q, goal, bank, cfg))
        # Bind every restart choice before consulting the physical model.
        unchanged = truth.path(q, u)
        for row in proposals:
            row["valid"] = None
            if row["accepted"]:
                pick = row["attempts"][row["restart"]]
                row.update(
                    model_miss=pick["model_miss"],
                    recorded_miss=pick["recorded_miss"],
                    replay_miss=pick.get("replay_miss"),
                    command_change=float(np.linalg.norm(pick["actions"] - u)),
                )
                try:
                    row.update(
                        physical(
                            truth,
                            q,
                            pick["actions"],
                            pick["predicted_endpoint"],
                            x,
                            unchanged,
                            bank,
                            min(h, cfg["K"]),
                        )
                    )
                except NUMERIC as exc:
                    row["audit_error"] = _error(exc)
            rows.append(row)
    return rows
