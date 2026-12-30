"""Invented linear maps and failure stubs only. No pushing plant or model."""

import json

import numpy as np
import pytest

from rechunk.recovery.shooting import _endpoint_jacobian, shoot


class Affine:
    limit = 1.0
    scale = np.ones(2)
    A = np.eye(2)
    B = np.eye(2)

    def __init__(self):
        self.calls = []

    def step(self, x, u):
        self.calls.append(u.copy())
        return self.A @ x + self.B @ u

    def jac(self, x, u):
        return np.tile(self.A, (len(u), 1, 1)), np.tile(self.B, (len(u), 1, 1))


def _solve(model, target, commands, **overrides):
    options = dict(key=18, restarts=3, lm_steps=4, endpoint_tol=1e-8)
    return shoot(model, np.zeros(2), target, commands, **{**options, **overrides})


def test_expert_uses_scaled_infinity_norm_and_no_derivatives():
    model = Affine()
    model.scale = np.array([4.0, 0.5])
    commands = np.array([[0.7, -1.0], [-0.5, 1.0]])
    target = commands.sum(axis=0) + 0.09 * model.scale
    result = _solve(model, target, commands, endpoint_tol=0.1)
    assert result.ok and result.reason == "ok"
    np.testing.assert_array_equal(result.u, commands)
    assert not np.shares_memory(result.u, commands)
    info = result.diagnostics
    assert info["endpoint_error"] == pytest.approx(0.09)
    assert info["model_calls"] == 2 and info["derivative_calls"] == 0
    assert info["selected_restart"] == 0 and info["restarts_attempted"] == 1
    assert info["iterations"] == 0 and info["seconds"] >= 0


def test_chain_rule_in_normalized_coordinates():
    model = Affine()
    model.A = np.array([[0.5, 1.0], [1.0, -0.5]])
    model.B = np.array([[2.0, -1.0], [0.0, 1.0]])
    model.scale = np.array([0.5, 3.0])
    model.limit = 0.25
    J = _endpoint_jacobian(model, np.zeros((4, 2)), np.zeros((3, 2)))
    A, B = model.A, model.B
    expected = np.hstack([A @ A @ B, A @ B, B]) * model.limit / model.scale[:, None]
    np.testing.assert_allclose(J, expected, rtol=1e-14)


def test_box_subproblem_redistributes_work_and_checks_final_step():
    model = Affine()
    model.B = np.array([[4.0, 1.0], [0.0, 0.0]])
    result = _solve(model, [4.5, 0], [[0, 0]], restarts=1, lm_steps=1, endpoint_tol=1e-3)
    # Clipping the unconstrained minimizer would leave a large residual.
    assert result.ok
    np.testing.assert_allclose(result.u, [[1.0, 0.5 / 1.001]], atol=1e-14, rtol=0)
    assert result.diagnostics["model_calls"] == 2
    assert result.diagnostics["derivative_calls"] == 1
    assert result.diagnostics["accepted_steps"] == 1
    assert np.abs(model.calls).max() <= model.limit


def test_saturated_expert_can_move_back_to_interior():
    model = Affine()
    model.limit = 0.25
    target = np.array([0.1, -0.04])
    result = _solve(model, target, [[-0.25, 0.25]])
    assert result.ok and result.diagnostics["selected_restart"] == 0
    np.testing.assert_allclose(result.u[0], target, atol=1e-8, rtol=0)
    assert np.abs(model.calls).max() <= model.limit


def test_distinct_winding_is_unreachable_and_restarts_share_a_stream():
    commands = np.array([[0.2, -0.6], [0.4, 1.0]])
    for count in (3, 5):
        model = Affine()
        model.B = np.zeros((2, 2))
        result = _solve(model, [0.0, 2 * np.pi], commands, restarts=count)
        assert not result.ok and result.u is None
        info = result.diagnostics
        assert info["selected_restart"] is None and info["restarts_attempted"] == count
        assert info["model_calls"] == info["derivative_calls"] == 2 * count
        assert [row["restart"] for row in info["restart_log"]] == list(range(count))
        for row in info["restart_log"]:
            assert row["reason"] == "stalled"
            assert row["endpoint_error"] == pytest.approx(2 * np.pi)
        random = np.random.default_rng(18).uniform(-1, 1, ((count - 2) * 2, 2))
        np.testing.assert_array_equal(
            model.calls, np.vstack([commands, np.zeros_like(commands), random])
        )


def test_nonfinite_partial_restart_counts_work_then_stops_at_first_success():
    class Broken(Affine):
        def step(self, x, u):
            return np.full_like(x, np.nan) if u[0] > 0 else super().step(x, u)

    result = _solve(Broken(), [0, 0], np.ones((3, 2)))
    assert result.ok
    np.testing.assert_array_equal(result.u, np.zeros((3, 2)))
    info = result.diagnostics
    assert info["selected_restart"] == 1 and info["restarts_attempted"] == 2
    assert [r["reason"] for r in info["restart_log"]] == ["nonfinite", "ok"]
    assert info["model_calls"] == 4 and info["derivative_calls"] == 0
    json.dumps(info, allow_nan=False)


def test_nonfinite_derivatives_cannot_produce_a_label():
    model = Affine()

    def broken_jac(x, u):
        return np.ones((len(u), 2, 2)), np.full((len(u), 2, 2), np.nan)

    model.jac = broken_jac
    result = _solve(model, [10, 10], np.zeros((2, 2)))
    assert not result.ok and result.u is None
    info = result.diagnostics
    assert info["derivative_calls"] == info["model_calls"] == 6
    assert all(r["reason"] == "nonfinite" for r in info["restart_log"])
    json.dumps(info, allow_nan=False)


def test_rejected_steps_consume_budget_and_reuse_derivative():
    class Unhelpful(Affine):
        def step(self, x, u):
            return x

    result = _solve(Unhelpful(), [0.5, 0.5], np.zeros((3, 2)), restarts=1)
    assert not result.ok and result.u is None
    info = result.diagnostics
    assert info["restart_log"][0]["reason"] == "lm_steps"
    assert info["iterations"] == 4 and info["accepted_steps"] == 0
    assert info["model_calls"] == 3 * 5 and info["derivative_calls"] == 3


@pytest.mark.parametrize(
    "options", [{"restarts": 0}, {"lm_steps": True}, {"key": None}, {"endpoint_tol": np.nan}]
)
def test_invalid_options_stop_before_work(options):
    model = Affine()
    with pytest.raises(ValueError):
        _solve(model, [1, 1], np.zeros((2, 2)), **options)
    assert not model.calls


@pytest.mark.parametrize("commands", [[[0, np.nan]], [[0, 1.01]], [[1, 2, 3]], []])
def test_invalid_expert_cannot_be_bypassed_by_zero_restart(commands):
    model = Affine()
    with pytest.raises(ValueError):
        _solve(model, [0, 0], commands)
    assert not model.calls
