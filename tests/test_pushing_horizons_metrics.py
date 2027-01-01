"""Synthetic traces only. No policies, solver calls or simulation."""

import numpy as np
import pytest

from experiments.pushing_horizons.metrics import METRICS, paired, score


def test_tracking_slice_wrap_scaling_and_frame_zero():
    ref = np.zeros((11, 8))
    ref[:, 2] = np.arange(11) / 10
    ref[:, 4] = np.pi - 0.02
    x = np.stack([ref, ref])
    x[1, 0, 0] = 900  # Handoff is excluded from all tracking means.
    x[1, 4, :4] += [0.1, 0.0, 0.03, -0.04]
    x[1, 4, 4] = -np.pi + 0.01
    x[1, 8, 5:] = [0.2, 0.4, -2]
    x[1, 10, 2] += 0.05  # Tracking continues after step eight.
    values = score(x, ref, np.zeros(3))
    assert values.keys() == set(METRICS) | {"first_success"}
    assert all(v.shape == (2,) for v in values.values())
    d4 = np.sqrt(1 + 0.5**2 + 0.03**2)
    d8 = np.sqrt(6)
    np.testing.assert_allclose(values["state_error_4"], [0, d4])
    np.testing.assert_allclose(values["state_error_8"], [0, d8])
    np.testing.assert_allclose(values["state_error_mean"], [0, (d4 + d8 + 0.5) / 10])
    np.testing.assert_allclose(values["position_error_m_4"], [0, 0.05])
    np.testing.assert_allclose(values["rotation_error_rad_4"], [0, 0.03])
    np.testing.assert_allclose(values["position_error_m_mean"], [0, 0.01])
    np.testing.assert_allclose(values["rotation_error_rad_mean"], [0, 0.003])
    assert x[1, 4, 4] == -np.pi + 0.01


def _trials():
    x = np.zeros((4, 9, 8))
    x[..., 2] = 0.04
    x[0, 0, 2] = 0.02  # Exactly on the boundary at handoff, subsequently lost.
    x[1, 8, 2:5] = [0, 0, 2 * np.pi]
    x[2, 2, 2] = 0
    x[2, 2, 4] = 0.3  # Translation and angular criteria pass at different times.
    x[3, 4:, 2] = 0
    return score(x, np.zeros((9, 8)), np.zeros(3))


def test_hit_requires_simultaneous_pose_agreement():
    scores = _trials()
    np.testing.assert_array_equal(scores["first_success"], [0, 8, -1, 4])
    np.testing.assert_array_equal(scores["success"], [True, True, False, True])
    np.testing.assert_array_equal(scores["final_success"], [False, True, False, True])
    np.testing.assert_allclose(scores["min_goal_error"], [1, 0, 2, 0], atol=1e-14)


def test_paired_contrast_preserves_direction_and_includes_ties():
    a = _trials()
    b = {name: x[[2, 1, 0, 2]] for name, x in a.items()}
    result = paired(a, b)
    assert "delta_first_success" not in result
    assert result["wins_success"] == 2 and result["losses_success"] == 1
    assert result["wins_final_success"] == 1 and result["losses_final_success"] == 0
    assert result["delta_success"] == result["delta_final_success"] == 0.25
    assert result["delta_min_goal_error"] == pytest.approx(-0.5)
    assert result["delta_position_error_m_8"] == pytest.approx(-0.01)


@pytest.mark.parametrize(
    "states,ref,goal",
    [
        (np.empty((0, 9, 8)), np.zeros((9, 8)), np.zeros(3)),
        (np.zeros((1, 8, 8)), np.zeros((8, 8)), np.zeros(3)),
        (np.zeros((1, 9, 8)), np.zeros((8, 8)), np.zeros(3)),
        (np.zeros((1, 9, 8)), np.zeros((9, 8)), np.zeros((1, 3))),
        (np.zeros((1, 9, 8)), np.full((9, 8), np.nan), np.zeros(3)),
        (np.zeros((1, 9, 8)), np.zeros((9, 8)), np.full(3, np.inf)),
    ],
)
def test_reject_short_misaligned_or_nonfinite_input(states, ref, goal):
    with pytest.raises(ValueError):
        score(states, ref, goal)


@pytest.mark.parametrize("bad", [[], [False], [True] * 5, [0, 1, 0, 2], [1, 0, np.nan, 1]])
def test_reject_bad_pairs(bad):
    a = _trials()
    with pytest.raises(ValueError):
        paired(a, dict(a, final_success=bad))
