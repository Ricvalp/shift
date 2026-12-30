"""Invented matrices and routing mocks only. No rollouts, RK4 or model inference."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.boundary import methods
from experiments.boundary import solver_algebra as alg
from rechunk.geometry.linear import Failure
from rechunk.geometry.options import Options
from rechunk.geometry.solver import Result

OPT = Options()


def test_physical_response_and_moving_target():
    F = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [2.0, -3.0, 0.0]])
    H = np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    J = np.array([[1.0, 2.0, 1.0], [2.0, 0.0, 1.0]])
    A = np.array([[1.0, -2.0], [1.0, 1.0]])
    drift = np.array([-0.5, 2.0])
    x = np.array([3.0, 1.0])
    b = alg.blocks(F, H, J, A, drift, OPT)
    kkt = np.block([[F.T @ F, J.T], [J, np.zeros((2, 2))]])
    actual = b.L @ x + b.drift_action
    expected = np.linalg.solve(kkt, np.r_[-F.T @ H @ x, drift - A @ x])
    np.testing.assert_allclose(actual, expected[:3], atol=1e-13)
    np.testing.assert_allclose(J @ b.L, -A, atol=1e-13)
    assert x @ b.P @ x == pytest.approx(np.linalg.norm((H + F @ b.L) @ x) ** 2)


def test_support_population_vs_design_and_signed_demand():
    L = np.array([[3.0, 4.0], [-1.0, 0.0]])
    signs = np.array([1.0, -1.0])
    np.testing.assert_allclose(alg.support(L, signs), [5.0, 1.0])
    np.testing.assert_allclose(
        alg.support(L, signs, shape=np.diag([4.0, 1.0])), [np.sqrt(52.0), 2.0]
    )
    np.testing.assert_allclose(
        alg.support(L, signs, design=np.array([[0.0, 1.0], [0.0, -1.0]])), [4, 0]
    )
    # Negative signed envelope is possible away from a centered law.
    h = alg.support(L, signs, mean=[-2.0, 0.0])
    np.testing.assert_allclose(h, [-1.0, -1.0])


def test_vertical_capacity_uses_both_signs_and_drift():
    U = np.array([1.0, 0.0, 0.0])
    b = SimpleNamespace(
        J=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        L=np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        drift_action=np.array([0.5, 0.0, 0.0]),
    )
    cap = alg.capacity(U, b, 1.0)
    assert cap["rho_lin"] == pytest.approx(1.0)
    assert cap["capacity_delta"] == pytest.approx([-1.5, 0.0, 0.0])
    assert alg.reserve(U, b, 1.0) == 0.0
    # A model drift larger than one unit cannot be neutralized at t=1
    # without accounting for membership in the t=0 box.
    b.drift_action[0] = 1.25
    assert alg.capacity(U, b, 1.0)["rho_lin"] == pytest.approx(0.75)


def test_strict_inward_without_two_free_columns_and_polar_check():
    J = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]])
    active = np.ones(3, bool)
    report = alg.inward(np.ones(3), J, active, 1e-9)
    assert report["inward"] and report["inward_polar"]
    assert report["gamma"] == pytest.approx(1)
    assert report["free_rank"] == 0
    report = alg.inward(np.array([1.0, 1.0, -1.0]), J, active, 1e-9)
    assert report["inward"] is False and report["inward_polar"] is False
    assert report["gamma"] == pytest.approx(0.0)


def test_outward_lift_can_have_inward_alternative():
    J = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    U = np.array([1.0, 0.0, 0.0])
    blk = alg.blocks(np.eye(3), np.zeros((3, 2)), J, -np.eye(2), np.zeros(2), OPT)
    info = alg.demand(
        blk, U, 1.0, np.array([1.0, 0.0]), np.zeros(2), U > 0, np.zeros(3, bool), 1e-10, OPT, False
    )
    assert info["blocked"] is True and info["feasible"] is True
    mask = np.array([True, True, False])
    check = alg.tangent(J, np.array([1.0, 0.0]), mask, np.ones(3), 1e-10)
    assert check["feasible"] is False and check["polar_error"] < 1e-10


def test_torque_feature_gram():
    U = np.array([3.0, -1.5, 0.0])
    base = np.eye(3) / 27
    for lam in (0, 9, 99, 999):
        new = base + alg.penalty(U, 3.0, lam)
        np.testing.assert_allclose(np.diag(new) * 27, 1 + lam * (U / 3.0) ** 8)


def test_box_qp_simultaneous_entry_then_release():
    J = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    G = np.eye(4)
    goal = np.array([1.5, -1.5])
    lo, hi = -np.ones(4), np.ones(4)
    x = np.array([0.95, -0.95, 0.0, 0.0])
    y, log = alg.box_qp(G, np.zeros(4), J, goal - J @ x, x, lo, hi, OPT)
    np.testing.assert_allclose(y, [1.0, -1.0, 0.5, -0.5], atol=1e-13)
    assert log["lower"] == [1] and log["upper"] == [0]
    assert min(log["bound_dual"]) > 0
    assert log["stationarity"] < 1e-12
    z, log = alg.box_qp(G, np.zeros(4), J, -goal, y, lo, hi, OPT)
    np.testing.assert_allclose(z, [0.25, -0.25, -0.25, 0.25], atol=1e-13)
    assert not log["lower"] and not log["upper"]
    with pytest.raises(Failure, match="qp_infeasible"):
        alg.box_qp(G, np.zeros(4), J, 2 * goal, np.zeros(4), lo, hi, OPT)


def test_vertical_qp_with_unbounded_free_coordinates():
    J = np.array([[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    lo = np.full(4, -np.inf)
    hi = np.array([-5.0, -2.0, np.inf, np.inf])
    z, log = alg.box_qp(np.eye(4), np.zeros(4), J, np.zeros(2), np.zeros(4), lo, hi, OPT)
    np.testing.assert_allclose(z, [-5.0, -2.0, 7.0, 0.0], atol=1e-12)
    assert log["stationarity"] < 1e-11


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("bounds", ["lift", "constrained"]),
        ("conditioning", ["lift"]),
        ("unavailable", ["constrained"]),
    ],
)
def test_combined_routing(reason, expected, monkeypatch):
    commands = np.array([[1.0], [2.0]])
    w = SimpleNamespace(U=commands, anchor=np.zeros(2))
    shifted = np.array([[0.2], [0.4]])
    reference = dict(actions=shifted, ok=reason != "unavailable")
    calls = []

    def mock_attempt(w, source, query, u, method, *args):
        calls.append(method)
        np.testing.assert_array_equal(u, commands if reason == "unavailable" else shifted)
        return Result(False, reason, None, dict(model_calls=2, derivative_calls=1), [])

    monkeypatch.setattr(methods, "_attempt", mock_attempt)
    result = methods.Window.correct(w, np.array([1.0, 0.0]), "combined", reference)
    assert calls == expected
    assert result.diagnostics["model_calls"] == 2 * len(expected)
    if reason == "unavailable":
        assert (
            methods.Window.correct(w, np.zeros(2), "shared", reference).reason
            == "reference_unavailable"
        )


def test_retry_failure_stage_uses_current_trial():
    from experiments.boundary.solver_path import System

    old = dict(s=0.1, end=0.5, accepted=False)
    new = dict(s=0.1, end=0.3, accepted=False)
    stub = SimpleNamespace(method="lift", C=3.0, last_s=0.3, log={"trace": [old, new]})
    with pytest.raises(Failure, match="bounds"):
        System.require_bounds(stub, np.array([1.25]))
    assert stub.log["last_bounds_trial"]["s"] == pytest.approx(0.2)
    stub.log["trace"].append(dict(s=0.1, end=0.2, accepted=False))
    System.require_bounds(stub, np.zeros(1))
    with pytest.raises(Failure, match="bounds"):
        System.require_bounds(stub, np.array([1.5]))
    assert stub.log["last_bounds_trial"]["s"] == pytest.approx(0.175)


def test_box_qp_coordinate_change_and_active_bounds():
    # Physical x = scale*v. A scalar clipping of the unconstrained solution
    # violates Jd=b here, so the QP must also move the free coordinate.
    J = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    x = np.array([3.95, 0.0, 0.0])
    cap = np.full(3, 4.0)
    G = np.diag([1.0, 2.0, 3.0])
    g = np.array([-0.3, 0.2, 0.1])
    rhs = np.array([0.6, -0.2])
    for scale in (1.0, 3.0, 4.0):
        y, info = alg.box_qp(
            G * scale**2, g * scale, J * scale, rhs, x / scale, -cap / scale, cap / scale, OPT
        )
        np.testing.assert_allclose(y * scale, [4.0, 0.275, -0.2], atol=1e-13)
        assert info["stationarity"] < 1e-12
        assert info["upper"] == [0]


def test_boundary_band_separates_ambiguous_from_strict_inward():
    J = np.eye(2)
    U = np.array([1.0 - 2e-10, 0.0])
    mask = np.array([False, False])
    near = np.array([True, False])
    b = alg.blocks(J, np.zeros((2, 2)), J, -J, np.zeros(2), OPT)
    result = alg.demand(b, U, 1.0, np.array([0.5, 0.0]), np.zeros(2), mask, near, 1e-10, OPT, False)
    assert result["blocked"] is None and result["feasible"] is None
    inward = alg.demand(
        b, U, 1.0, np.array([-0.5, 0.0]), np.zeros(2), mask, near, 1e-10, OPT, False
    )
    assert inward["blocked"] is False and inward["feasible"] is True
