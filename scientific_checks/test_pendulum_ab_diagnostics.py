"""User-run A checks on real pendulum dynamics, excluded from default collection."""

import json

import numpy as np
import pytest

from experiments.pendulum_ab import diagnostics as d
from rechunk.recovery import pendulum
from rechunk.recovery.transport import dynamics


def test_scaled_endpoint_sensitivities_against_finite_differences():
    exact = dynamics(pendulum)
    x = np.array([0.3, -0.5])
    u = np.linspace(-1.0, 0.8, d.B)[:, None]
    jac = d._Derivative.along(exact, exact.path(x, u), u)
    dx = np.array([-0.7, 0.4])
    du = np.sin(np.arange(d.B))

    def perturb(eps):
        return exact.path(x + eps * dx * exact.scale, u + eps * du[:, None] * exact.limit)

    eps = 1e-5
    numeric = exact.residual(perturb(eps), perturb(-eps)) / (2 * eps)
    for h in d.HORIZONS:
        analytic = jac.initial(h) @ dx + jac.controls(h) @ du[:h]
        np.testing.assert_allclose(analytic, numeric[h], rtol=1e-6, atol=1e-8)


def test_exact_forecaster_replays_nontrivial_correction_and_detects_invalid_gate():
    exact = dynamics(pendulum)
    u = np.zeros((d.B, 1))
    x = np.zeros((d.B + 1, 2))
    # A small constant torque balances gravity at the displaced equilibrium.
    q = 0.01
    action = np.full_like(u, pendulum.G * np.sin(q))
    start = dict(episode=0, time=0, start=17, query=[q, 0.0])
    data = dict(x=x[None], u=u[None])
    bank = dict(epsilon=0.02, envelope=1.0)
    record = d.diagnose(start, data, exact, bank, {17: action})
    json.dumps(record, allow_nan=False)
    assert record["gates"]["recognized_recorded"] and record["gates"]["recognized_replay"]
    assert record["gates"]["true_miss"] == pytest.approx(q)
    for r in record["forecasts"]:
        for key in ("endpoint_error", "one_step_rms", "action_jac_error", "forced_state_jac_error"):
            assert r[key] == pytest.approx(0.0, abs=1e-12)
    for r in record["responses"]:
        assert r["directional_error"] == r["finite_error"] == 0.0
    with pytest.raises(ValueError, match="physical replay"):
        d.diagnose(start, data, exact, dict(bank, epsilon=0.005), {17: action})
