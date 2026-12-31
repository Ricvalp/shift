"""Operator-run B integration checks. These execute pendulum replay and corrective solvers."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.pendulum_ab.design import TARGETS
from experiments.pendulum_ab.evaluate import evaluate
from experiments.pendulum_learned.evaluate import constrained_attempt
from experiments.pendulum_learned.report import METHODS
from rechunk.recovery import pendulum, swing, transport


def _case(query, horizons, torque=0.0):
    truth = transport.dynamics(pendulum)
    u = np.full((max(horizons), 1), torque)
    x = truth.path(np.zeros(2), u)
    data = dict(x=x[None], u=u[None])
    cfg = dict(
        horizons=horizons,
        frames=len(x),
        K=2,
        restarts=3,
        lm_steps=40,
        solver=dict(max_step=0.25, endpoint_tol=1e-6, rtol=1e-4, atol=1e-6),
    )
    start = dict(
        episode=0,
        time=0,
        episode_id=31,
        start=0,
        anchor=0,
        radius=0.5,
        one_step_status="unresolved",
        query=query,
    )
    bank = dict(epsilon=5e-4, envelope=5.0, starts=[start])
    return truth, start, bank, data, cfg


def _chosen(row):
    assert row["accepted"], row
    return row["attempts"][row["restart"]]


def test_b1_recorded_reproduces_1a_while_exact_replay_coincides():
    truth, start, bank, data, cfg = _case([0, 0.008], [1, 4])

    def policy(x):
        return np.zeros((*x.shape[:-1], 1))

    old = swing.evaluate_start(start, bank, data, truth, [], policy, cfg)
    for h in cfg["horizons"]:
        old.append(constrained_attempt(start, bank, data, truth, truth, cfg, h))
    new = evaluate(start, bank, data, truth, cfg, METHODS)
    assert len(new) == len(METHODS) * len(cfg["horizons"]) * len(TARGETS)
    assert any(r["accepted"] and r["valid"] for r in new)
    for r in new:
        # The equilibrium demonstration has no model drift. Both arms should
        # reproduce the original start, horizon and first-valid restart.
        baseline = [a for a in old if a["horizon"] == r["horizon"] and a["method"] == r["method"]]
        assert [a["model_valid"] for a in baseline] == [a["model_valid"] for a in r["attempts"]]
        first = next((a for a in baseline if a["first"]), None)
        assert r["accepted"] == (first is not None)
        if first is None:
            assert r["restart"] is None
            continue
        assert r["restart"] == first["restart"]
        assert r["valid"] == first["valid"]
        np.testing.assert_allclose(_chosen(r)["actions"], first["actions"], rtol=0, atol=1e-11)
        for k in ("model_miss", "end_error", "refined_miss", "handoff_benefit", "end_benefit"):
            assert r[k] == pytest.approx(first[k], abs=1e-11)


@pytest.mark.parametrize("h, methods", [(2, METHODS), (1, ("tube",))])
def test_wrong_torque_offset_separates_model_and_physical_targets(h, methods):
    # A biased double integrator at the equilibrium of the true pendulum.
    # With two steps its endpoint uniquely determines both controls.
    truth, start, bank, data, cfg = _case([0, 0], [h])
    dt, bias = pendulum.DT, 0.2
    A = np.array([[1.0, dt], [0, 1.0]])
    B = np.array([[dt**2 / 2], [dt]])

    def step(x, u):
        return x @ A.T + (u + bias) @ B.T

    def jac(x, u):
        shape = np.broadcast_shapes(x.shape[:-1], u.shape[:-1])
        return np.broadcast_to(A, (*shape, 2, 2)), np.broadcast_to(B, (*shape, 2, 1))

    model = replace(truth, step=step, jac=jac)
    rows = evaluate(start, bank, data, model, cfg, methods)
    assert len(rows) == 2 * len(methods)
    for r in rows:
        assert r["expert_model_miss"] > bank["epsilon"]
        if r["target"] == "replay":
            # The replay target is the biased model's endpoint under zero
            # actions. The physical audit must still compare to equilibrium.
            pick = _chosen(r)
            np.testing.assert_allclose(pick["actions"], 0, atol=1e-10)
            assert r["model_miss"] < 1e-10
            assert r["recorded_miss"] > bank["epsilon"]
            assert r["valid"] and r["end_error"] < 1e-10
        elif r["method"] == "unchanged":
            assert not r["accepted"] and r["reason"] == "model_miss"
        else:
            pick = _chosen(r)
            if r["method"] == "tube":
                # The closest feasible one-step action stops at the near
                # boundary, so it only partially compensates the bias.
                width = bank["epsilon"] / np.linalg.norm(B[:, 0] / model.scale)
                np.testing.assert_allclose(pick["actions"], -bias + width, atol=1e-8)
                assert r["model_miss"] == pytest.approx(bank["epsilon"], abs=1e-10)
            else:
                np.testing.assert_allclose(pick["actions"], -bias, atol=1e-5)
                assert r["model_miss"] < 1e-6
            assert r["end_error"] > bank["epsilon"] and not r["valid"]


def test_shooting_cannot_pick_the_physically_better_restart():
    truth, start, bank, data, cfg = _case([0, 0], [1], torque=0.5)

    # Insensitive model. Every action is predicted to apply the expert torque.
    def step(x, u):
        return truth.step(x, np.full_like(u, 0.5))

    def jac(x, u):
        A, B = truth.jac(x, np.full_like(u, 0.5))
        return A, np.zeros_like(B)

    model = replace(truth, step=step, jac=jac)
    for r in evaluate(start, bank, data, model, cfg, ("shooting",)):
        assert all(a["model_valid"] for a in r["attempts"])
        assert r["restart"] == 0 and not r["valid"]
        alternative = truth.path(start["query"], r["attempts"][1]["actions"])
        assert truth.distance(alternative[-1], data["x"][0, -1]) < bank["epsilon"]


def test_b3_reaches_ball_in_one_step_without_relaxing_the_physical_gate():
    # A speed perturbation under one held torque. Cancelling it leaves a
    # nonzero angle displacement, smaller than the physical tolerance.
    truth, start, bank, data, cfg = _case([0, 0.008], [1])
    rows = evaluate(start, bank, data, truth, cfg, ("unchanged", "constrained", "tube"))
    for r in rows:
        if r["method"] != "tube":
            assert not r["accepted"], r
            continue
        pick = _chosen(r)
        assert r["tube_qps"] > 0
        assert 0 < np.abs(pick["actions"]).max() < truth.limit
        assert cfg["solver"]["endpoint_tol"] < r["model_miss"] <= bank["epsilon"]
        assert r["end_error"] <= bank["epsilon"]
        independent = pendulum.refined(start["query"], pick["actions"])
        miss = truth.distance(independent[-1], data["x"][0, -1])
        assert r["refined_miss"] == pytest.approx(miss, abs=1e-12)
        assert r["valid"] == (miss <= bank["epsilon"] and r["envelope_ok"])
