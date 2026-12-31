"""Artificial matrices, displacements and reports only. No rollouts or rendering."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.pendulum_ab import diagnostics as d


def test_scaled_derivative_blocks_and_prefix_slicing():
    # Dimensionless local Jacobians should be [[1, 2], [1, 0]] and [[1], [1]].
    a = np.tile([[1.0, 1.0], [2.0, 0.0]], (2, 1, 1))
    b = np.tile([[0.5], [1.0]], (2, 1, 1))
    matrices = SimpleNamespace(scale=np.array([2.0, 4.0]), limit=4.0, jac=lambda x, u: (a, b))
    jac = d._Derivative.along(matrices, np.empty((3, 2)), np.empty((2, 1)))
    np.testing.assert_array_equal(jac.controls(1), [[1.0], [1.0]])
    np.testing.assert_array_equal(jac.initial(2), [[3.0, 2.0], [1.0, 2.0]])
    np.testing.assert_array_equal(jac.controls(2), [[3.0, 1.0], [1.0, 1.0]])


def test_singular_modes_distinguish_sign_rank_and_repeated_values():
    mat = np.array([[4.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    flipped = d._spectrum(mat, -2 * mat)
    assert flipped["weak_left_cos"] == flipped["weak_right_cos"] == 1
    assert flipped["weak_effect_cos"] == -1 and flipped["weak_effect_gain"] == 2

    tied = d._spectrum(mat, np.eye(2, 3))
    assert tied["strong_left_cos"] is None and tied["weak_right_cos"] is None
    assert tied["weak_effect_gain"] == 1  # True direction remains defined.
    almost_tied = d._spectrum(np.diag([1.0, 1.0 - 1e-7]), np.eye(2))
    assert almost_tied["strong_effect_cos"] is None
    lost = d._spectrum(mat, mat * np.array([[1.0], [0.0]]))
    assert lost["strong_right_cos"] == 1 and lost["weak_effect_gain"] == 0
    assert lost["weak_right_cos"] is None and lost["weak_effect_cos"] is None
    thin = d._spectrum(mat[:, :1], mat[:, :1])
    assert thin["weak_true"] is None and thin["strong_effect_cos"] == 1


def _chart():
    scale = np.array([1.0, 4.0])

    def residual(x, y):
        theta, omega = x - y
        return np.array([np.arctan2(np.sin(theta), np.cos(theta)), omega]) / scale

    return SimpleNamespace(residual=residual, limit=2.0, scale=scale)


def test_angular_winding_and_same_state_derivative_comparison():
    chart = _chart()
    a = np.tile(np.eye(2), (2, 1, 1))
    b = np.ones((2, 2, 1))
    bad = b.copy()
    bad[1] *= -1
    exact = d._Derivative(a, b, d.sensitivities(a, b))
    drift = d._Derivative(a, bad, d.sensitivities(a, bad))
    predicted = np.array([[0, 0], [0.1, 0], [2 * np.pi + 0.3, 1.6]])
    forecast = d._Forecast(
        np.zeros_like(predicted), predicted, exact, drift, exact, np.array([0.1, 0.1])
    )
    row = forecast.measurements(2, chart, 0.1)
    assert row["theta_error"] == pytest.approx(0.3)
    assert row["theta_error_unwrapped"] == pytest.approx(2 * np.pi + 0.3)
    assert row["error_over_epsilon"] == pytest.approx(5.0)
    assert row["forced_action_jac_relative"] == row["local_action_relative"] == 0
    assert row["action_jac_relative"] == pytest.approx(np.sqrt(2))


def test_wrapped_finite_change_and_unwrapped_tangent_have_different_errors():
    chart = _chart()

    def jac(coefficient):
        chain = np.zeros((2, 2, 3))
        chain[1, 0, 2] = coefficient
        chain[1, :, :2] = np.eye(2)
        return d._Derivative(None, None, chain)

    base = SimpleNamespace(
        real=np.zeros((2, 2)),
        predicted=np.zeros((2, 2)),
        exact_jac=jac(2 * np.pi),
        wm_jac=jac(-2 * np.pi),
    )
    changed = SimpleNamespace(
        real=np.array([[0, 4], [np.pi - 0.05, 0]]),
        predicted=np.array([[0, 4], [-np.pi + 0.05, 0]]),
    )
    action = d._response(chart, base, changed, 1, np.array([[1.0], [8.0]]))
    assert action["finite_error"] == pytest.approx(0.1)
    assert action["directional_error"] == pytest.approx(2 * np.pi)
    assert action["directional_relative"] == 2
    assert action["directional_cos"] == -1
    assert action["input_norm"] == 0.5
    start = d._response(chart, base, changed, 1)
    assert start["directional_true_omega"] == 1 and start["directional_error"] == 0
    zero = d._response(chart, base, base, 1)
    assert zero["finite_relative"] is None and zero["directional_cos"] is None


def test_recognition_uses_both_targets_and_whole_predicted_speed_envelope():
    chart = SimpleNamespace(distance=lambda a, b: np.linalg.norm(a - b))
    bank = dict(epsilon=0.1, envelope=1.0)
    zeros = np.zeros((d.B + 1, 2))
    unchanged = SimpleNamespace(real=zeros + [0.2, 0], predicted=zeros + [0.6, 0])
    changed = SimpleNamespace(real=zeros, predicted=zeros + [0.5, 0])
    args = (chart, bank, np.zeros(2), np.array([0.5, 0.0]), unchanged, changed)
    result = d._recognition(*args)
    assert result["recognized_replay"] and not result["recognized_recorded"]
    assert result["true_benefit"] == pytest.approx(0.2)
    assert result["recorded_benefit"] == pytest.approx(0.1)
    changed.predicted[4, 1] = -1.1
    assert not d._recognition(*args)["recognized_replay"]


def _records(ids, corrected):
    bank = dict(
        starts=[
            dict(start=i, anchor=1, time=7, episode_id=8, radius=0.1, direction=i) for i in ids
        ],
        epsilon=0.01,
        envelope=10,
    )
    rows = []
    for i in ids:
        gates = None
        if i in corrected:
            gates = dict(recognized_recorded=i == 9, recognized_replay=False)
        forecasts, responses = [], []
        for h in d.HORIZONS:
            forecasts.append(dict(kind="expert", horizon=h, endpoint_error=0.25))
            forecasts.append(dict(kind="perturbed", horizon=h, endpoint_error=i))
            responses.append(dict(kind="perturbation", horizon=h, finite_relative=0.9))
            if i in corrected:
                forecasts.append(dict(kind="corrected", horizon=h, endpoint_error=i - 1))
                responses.append(
                    dict(
                        kind="correction",
                        horizon=h,
                        directional_relative=None if i == 9 else 2.0,
                        finite_relative=None,
                    )
                )
        rows.append(dict(start=i, forecasts=forecasts, responses=responses, gates=gates))
    return bank, rows


def test_summary_matching_deduplication_and_missing_ratios(tmp_path, monkeypatch):
    labels = {9: None, 21: None}
    bank, rows = _records([21, 3, 9], labels)
    monkeypatch.setattr(d, "_movies", lambda *args: None)
    logged = {}
    summary = d.save(
        rows, tmp_path, SimpleNamespace(metrics=logged.__setitem__), bank, None, None, labels
    )
    assert summary["anchors"] == 1 and summary["starts"] == 3 and summary["corrected"] == 2
    assert summary["perturbed_error"] == 11 and summary["paired_perturbed_error"] == 15
    assert summary["corrected_error"] == 14 and summary["recognized_recorded"] == 1
    assert summary["directional_relative"] == 2 and summary["finite_relative"] is None
    assert logged["diagnostics/correction/h64"]["directional_relative_defined"] == 1
    assert "1 / 2" in (tmp_path / "diagnostics.md").read_text()


def test_no_corrections_and_corrupt_worker_records():
    bank, rows = _records([7, 9], {})
    forecasts, responses, gates = d._tables(rows, bank, {})
    summary = d._summary(list(d._aggregate(forecasts, responses)), gates)
    assert summary["corrected"] == 0 and summary["corrected_error"] is None
    with pytest.raises(ValueError, match="start"):
        d._tables(rows[:1], bank, {})
    with pytest.raises(ValueError, match="coverage"):
        d._tables(rows, bank, {9: None})
    rows[0]["forecasts"].append(rows[0]["forecasts"][0])
    with pytest.raises(ValueError, match="forecasts"):
        d._tables(rows, bank, {})
