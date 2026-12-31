"""Small algebra fixtures only. No dynamics, continuation, or recovery runs."""

import numpy as np
import pytest

from experiments.pendulum_ab.tube import _kkt, _qp
from rechunk.geometry.linear import Failure
from rechunk.geometry.options import Options


def solve(M, g, D, r, v, radius):
    lo = -np.ones_like(v)
    return _qp(M, g, D, r, v, lo, -lo, radius, Options())


def test_inside_ball_keeps_metric_optimum_with_nonzero_residual():
    M = np.array([[3.0, 0.5], [0.5, 1.0]])
    v = np.array([0.3, -0.2])
    d = np.array([-0.15, 0.1])
    y, report = solve(M, -M @ d, np.eye(2), np.array([0.12, -0.14]), v, 0.2)
    np.testing.assert_allclose(y, v + d, atol=1e-14)
    assert report["endpoint"] == pytest.approx(0.05)
    assert report["tube_dual"] == 0


def test_active_ball_with_nondiagonal_metric_and_nonzero_linear_cost():
    M = np.array([[3.0, -0.2], [-0.2, 1.0]])
    D = np.array([[0.5, -0.2], [1.0, 2.0]])
    v = np.array([0.2, -0.15])
    x = np.array([-0.3, 0.4])
    residual = np.array([0.3, 0.4])
    # Construct the linear term using the target solution and multiplier.
    g = -M @ (x - v) - 2 * D.T @ residual
    r = residual - D @ (x - v)
    y, report = solve(M, g, D, r, v, 0.5)
    np.testing.assert_allclose(y, x, rtol=0, atol=1e-9)
    assert np.linalg.norm(r + D @ (y - v)) <= 0.5
    assert report["tube_dual"] == pytest.approx(1.0)
    assert max(report["stationarity"], report["complementarity"]) < 1e-9


def test_uncontrollable_component_uses_some_of_the_radius():
    D = np.array([[2.0], [0.0]])
    v = np.array([0.2])
    r = np.array([0.9, 0.3])
    x, report = solve(np.eye(1), np.zeros(1), D, r, v, 0.5)
    # The first row can use sqrt(.5**2 - .3**2) = .4.
    np.testing.assert_allclose(x, [-0.05], rtol=0, atol=1e-9)
    assert report["endpoint"] <= 0.5
    with pytest.raises(Failure, match="tube_face_gap"):
        solve(np.eye(1), np.zeros(1), D, r, v, 0.29)


def test_torque_box_and_ball_both_bind():
    v = np.array([1.0, 0.25])
    x = np.array([1.0, -0.5])
    M = np.array([[2.0, 0.5], [0.5, 1.5]])
    e = np.array([0.0, 0.2])
    g = -M @ (x - v) - 2 * e - np.array([1.0, 0])
    y, report = solve(M, g, np.eye(2), e - (x - v), v, 0.2)
    np.testing.assert_allclose(y, x, atol=1e-9, rtol=0)
    assert y[0] == 1
    assert report["tube_dual"] == pytest.approx(0.4)
    assert report["endpoint"] <= 0.2


def test_simultaneous_wrong_face_requires_release():
    M = np.array([[1.0, -0.8], [-0.8, 1.0]])
    # Both unrestricted coordinates exceed +1. Once x[0] binds, x[1] is free.
    g = -M @ (np.array([2.0, 1.2]) - np.ones(2))
    x, report = solve(M, g, np.zeros((2, 2)), np.zeros(2), np.ones(2), 0.1)
    np.testing.assert_allclose(x, [1.0, 0.4], rtol=0, atol=1e-12)
    assert report["stationarity"] < 1e-12


def test_unreachable_ball_never_returns_a_clipped_solution():
    with pytest.raises(Failure, match="tube_qp_failed"):
        solve(np.eye(1), np.zeros(1), np.ones((1, 1)), np.array([1.5]), np.zeros(1), 0.2)


def test_kkt_rejects_bad_sign_and_noncomplementary_multipliers():
    lo = -np.ones(1)
    at_upper = -lo
    r = np.array([0.1])
    args = (np.eye(1), r, at_upper, lo, at_upper, 0.2)
    assert _kkt(np.ones(1), *args, 0, 1e-9)["stationarity"] == 1
    assert _kkt(-np.ones(1), *args, 1, 1e-9)["complementarity"] == pytest.approx(0.1)
    with pytest.raises(Failure, match="tube_dual"):
        _kkt(-np.ones(1), *args, -1, 1e-9)


def test_nonfinite_matrix_rejected_before_factorization():
    with pytest.raises(Failure, match="nonfinite"):
        solve(np.eye(1), np.array([np.nan]), np.eye(1), np.zeros(1), np.zeros(1), 0.1)


def test_weak_direction_needs_a_small_enough_boundary_guard():
    # A large multiplier amplifies even a tiny displacement inside the ball.
    D = np.array([[0.001]])
    y, report = solve(np.eye(1), np.zeros(1), D, np.array([0.0105]), np.zeros(1), 0.01)
    assert y[0] == pytest.approx(-0.5, abs=1e-9)
    assert report["tube_dual"] == pytest.approx(500)
    assert report["endpoint"] <= 0.01
    assert report["complementarity"] < 1e-9


@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_exact_box_vertex_contact_can_have_a_nonzero_radial_dual(sign):
    # The box meets the ball at one endpoint only. Tightening the radius for
    # roundoff in the unrestricted solve must not delete this feasible vertex.
    r = np.array([-1.125 * sign])
    x, metrics = solve(np.eye(1), np.zeros(1), np.eye(1), r, np.zeros(1), 0.125)
    assert x[0] == sign
    assert metrics["endpoint"] == 0.125
    assert metrics["tube_dual"] == 1
    assert metrics["stationarity"] == metrics["complementarity"] == 0
