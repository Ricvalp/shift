"""Researcher-run B3 checks. The affine and cubic plants have known solutions."""

import numpy as np
import pytest

from experiments.boundary.methods import Window, model
from experiments.pendulum_ab.tube import correct
from rechunk.geometry.options import Options
from rechunk.recovery.transport import Dynamics


def window(anchor=(0.0, 0.0), target=None, command=0.0, n=1, cubic=0.0):
    def step(x, u):
        return x + np.array([u[0] + cubic * u[0] ** 3, 0.0])

    def jac(x, u):
        d = np.zeros((len(x), 2, 1))
        d[:, 0, 0] = 1 + 3 * cubic * u[:, 0] ** 2
        return np.broadcast_to(np.eye(2), (len(x), 2, 2)), d

    dyn = Dynamics(step, jac, scale=np.array([1.0, 2.0]), limit=3.0, angle=0)
    options = Options(max_step=0.2, max_retries=4)
    return Window(dyn, anchor, np.full((n, 1), command), target, options=options)


def test_tube_tracks_ball_in_the_local_winding():
    x = np.array([np.pi - 0.04, 0.0])
    w = window(x, target=np.array([-np.pi + 0.04, 0.0]))
    res = correct(w, x, 0.02)
    assert res.ok, res.diagnostics
    assert res.u[0, 0] == pytest.approx(0.06, abs=1e-8)
    assert res.diagnostics["target_drift"] == pytest.approx([0.08, 0.0])
    assert 0.019999 <= res.diagnostics["endpoint_error"] <= 0.02
    assert res.diagnostics["max_tube_error"] <= 0.02
    assert res.diagnostics["tube_contacts"] > 0
    assert all(
        r["error"] <= 1 and r["first"]["endpoint"] <= 0.02 and r["second"]["endpoint"] <= 0.02
        for r in res.diagnostics["trace"]
        if r["accepted"]
    )


def test_irreducible_scaled_speed_leaves_only_part_of_radius_for_angle():
    w = window()
    query = np.array([0.25, 0.06])
    res = correct(w, query, 0.05)
    assert res.ok, res.diagnostics
    assert res.u[0, 0] == pytest.approx(-0.21, abs=1e-8)
    assert w.dyn.distance(w.dyn.path(query, res.u)[-1], w.target) <= 0.05
    # Rank one makes the exact endpoint impossible even with unlimited torque.
    assert not w.correct(query, "constrained").ok


def test_interior_tube_includes_the_rollout_mixed_term():
    w = window(n=2)
    res = correct(w, np.array([0.2, 0.0]), 0.05)
    assert res.ok, res.diagnostics
    # min (du/3)^2 + (dx + du)^2 gives du = -0.9 dx.
    np.testing.assert_allclose(res.u.ravel(), [-0.18, 0], atol=1e-9)
    assert res.diagnostics["tube_contacts"] == 0
    assert res.diagnostics["endpoint_error"] == pytest.approx(0.02)
    assert res.diagnostics["model_calls"] == res.diagnostics["derivative_calls"] + 3 * w.B


def test_projection_relinearizes_the_nonlinear_map():
    w = window(cubic=0.2)
    res = correct(w, np.array([0.25, 0.0]), 0.05)
    assert res.ok, res.diagnostics
    u = res.u[0, 0]
    assert u + 0.2 * u**3 == pytest.approx(-0.2, abs=1e-8)
    assert res.diagnostics["repairs"] > 0
    assert res.diagnostics["max_kkt_residual"] <= 1e-8


def test_torque_box_failure_is_explicit():
    res = correct(window(command=-2.9), np.array([0.22, 0]), 0.05)
    assert not res.ok and res.u is None
    assert res.diagnostics["failed_s"] < 1.0
    assert res.diagnostics["rejected_steps"] > 0
    assert res.diagnostics["tube_qps"] > 0
    assert res.diagnostics["detail"]


def test_real_plant_identity_transport():
    w = Window(model(), np.array([1.4, -0.6]), np.array([[3.0], [1.5], [-2.4]]))
    res = correct(w, w.anchor, 0.01)
    assert res.ok, res.diagnostics
    np.testing.assert_allclose(res.u, w.U, rtol=0, atol=1e-12)
    assert res.diagnostics["min_slack"] >= 0
