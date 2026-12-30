"""Researcher-run physical integration checks. No external data or training."""

import numpy as np
import pytest

from experiments.boundary.methods import Window, _Gravity, model
from experiments.boundary.solver_path import System
from experiments.pendulum_torque import TorqueLift
from rechunk.geometry.continuation import continuation
from rechunk.geometry.linear import Failure, inf
from rechunk.geometry.options import Options
from rechunk.io import encode
from rechunk.recovery import pendulum as plant
from rechunk.recovery.transport import correct

Q = np.array([0.37, -0.28])
U = np.array([1.0, -0.7, -0.5, 0.4, 0.6, -1.2, 0.7, -0.6])[:, None]
OPTIONS = Options(
    max_step=0.25,
    endpoint_tol=1e-6,
    max_retries=8,
    max_steps=128,
    direct_maxiter=100,
    rtol=1e-4,
    atol=1e-6,
)


@pytest.mark.parametrize("offset", [0.0, 0.05, -0.02])
def test_shifted_model_gravity_and_rk4_jacobian(offset):
    dyn = model(4.0, offset)
    np.testing.assert_array_equal(dyn.scale, [1.0, np.sqrt(9.81)])
    at = _Gravity(9.81)
    np.testing.assert_array_equal(at.step(Q, U[0]), plant.exact_step(Q, U[0]))
    for expected, actual in zip(plant.exact_jac(Q, U[0]), at.jac(Q, U[0]), strict=True):
        np.testing.assert_array_equal(actual, expected)
    step = 1e-5
    x = np.r_[Q, U[0]]

    def f(x):
        return dyn.step(x[:2], x[2:])

    num = np.column_stack([(f(x + step * e) - f(x - step * e)) / (2 * step) for e in np.eye(3)])
    np.testing.assert_allclose(np.column_stack(dyn.jac(Q, U[0])), num, rtol=1e-7, atol=1e-11)


@pytest.mark.parametrize("S,C", [(3.0, 3.0), (4.0, 3.0), (3.0, 4.0), (4.0, 4.0)])
def test_coordinates_drift_and_metric(S, C):
    target = model().path(Q, U)[-1]
    w = Window(model(C, 0.05), Q, U, target, S)
    q = Q + [0.01, -0.02]
    sys = System(w, Q, q, U, "lift")
    assert inf(w.drift) > 0
    np.testing.assert_allclose(sys.expert, U / 3)
    h, dh = sys.prefix(0.0, True)
    lin = sys.linearize(h, sys.expert, dh)
    b = w.blocks()
    x = dh / w.dyn.scale
    np.testing.assert_allclose(lin.D, 3 * b.J, atol=1e-14)
    np.testing.assert_allclose(lin.dh_end, b.A @ x - w.drift, atol=1e-14)
    np.testing.assert_allclose(lin.M, 9 * b.G, atol=1e-14)
    np.testing.assert_allclose(lin.mixed, 3 * b.N @ x, atol=1e-14)
    expected = b.L @ x + b.drift_action
    actual = sys.direction(lin, sys.factor(lin), -lin.dh_end, lin.mixed)
    np.testing.assert_allclose(3 * actual[:, 0], expected, atol=1e-11)
    assert sys.box()[1][0] == C / 3
    with pytest.raises(Failure, match="bounds"):
        sys.require_bounds(np.full_like(U, (C + 0.001) / 3))
    # A new reference must never redefine the target or its velocity.
    shifted = System(w, Q, q, U + 0.01, "lift")
    np.testing.assert_array_equal(shifted.target, sys.target)
    np.testing.assert_array_equal(shifted.drift, sys.drift)


def test_one_step_records_incompatible_rank():
    w = Window(model(), Q, U[:1], options=OPTIONS)
    ref = w.reference(0.001)
    assert not ref["ok"] and ref["reason"] == "incompatible"
    assert w.correct(Q, "shared", ref).reason == "reference_unavailable"
    encode(ref)


def test_multiply_active_reference_and_bounded_path():
    # A strictly inward vertical exists because free columns span the terminal chart.
    commands = U.copy()
    commands[0] = 3
    commands[3] = -3
    w = Window(model(), Q, commands, options=OPTIONS.strict())
    info = w.diagnostics()
    assert info["active"] == [0, 3]
    assert info["inward"] and info["inward_polar"] and info["free_rank"] == 2
    r = min(1e-4, info["rho_lin"] / 10)
    assert r > 0
    local = w.local_reference(r)
    assert local["ok"], local
    assert local["min_slack"] > 0
    assert local["endpoint_error"] <= w.options.endpoint_tol
    assert local["repair_inf"] < local["buffer_inf"]
    assert local["zero_check"]["ok"]
    finite = w.reference(r)
    assert finite["ok"], finite
    assert finite["min_slack"] > 0 and finite["zero_check"]["vs_expert"] > 0
    # The same reference and original target are reused in opposite directions.
    saved = encode(finite)
    for sign in (-1, 1):
        q = Q + [sign * 0.01 * r, 0.0]
        res = w.correct(q, "shared", finite)
        assert res.ok, res.diagnostics
        assert inf(res.u) <= 3
        assert inf((w.dyn.path(q, res.u)[-1] - w.nominal) / w.dyn.scale) <= w.options.endpoint_tol
    assert saved == encode(finite)
    # Choose the sign whose ordinary predictor demands a larger first torque.
    q = Q + np.sign(w.blocks().L[0, 0]) * np.array([0.01 * r, 0.0])
    audit = w.direction(q)
    assert audit["blocked"] and audit["feasible"]
    assert w.correct(q, "lift").reason == "bounds"
    result = w.correct(q, "constrained")
    assert result.ok, result.diagnostics
    assert inf(result.u) <= 3 and result.diagnostics["endpoint_error"] <= w.options.endpoint_tol
    for step in result.diagnostics["trace"]:
        if step["accepted"]:
            for key in ("first", "second"):
                record = step[key]
                assert record["slack"] >= 0 and record["complementarity"] <= 1e-8
                assert record["stationarity"] <= 1e-8
    encode(result.diagnostics)


@pytest.mark.parametrize("method", ["direct", "lift", "fixed"])
def test_same_legacy_physical_path(method):
    q = Q + [2.0e-4, -3.0e-4]
    dyn = model()
    target = dyn.path(Q, U)[-1]
    expected = correct(dyn, Q, q, U, method, target=target, options=OPTIONS)
    result = Window(dyn, Q, U, target, options=OPTIONS).correct(q, method)
    assert expected.reason == result.reason and expected.ok
    np.testing.assert_array_equal(expected.u, result.u)
    for k in ("model_calls", "derivative_calls", "objective"):
        assert expected.diagnostics[k] == result.diagnostics[k]
    encode(result.diagnostics)


def test_matches_historical_relaxed_box_and_smooth_drift():
    target = model().path(Q, U)[-1]
    q = Q + [0.0002, -0.0003]
    old = TorqueLift(model(), Q, q, U, target, "lift", OPTIONS)
    expected = 3 * continuation(old, None)
    new = Window(model(4), Q, U, target, options=OPTIONS)
    result = new.correct(q, "lift")
    np.testing.assert_array_equal(expected, result.u)
    shifted = Window(model(4, 0.02), Q, U, target, options=OPTIONS)
    moved = shifted.correct(q, "constrained")
    assert moved.ok, moved.diagnostics
    miss = shifted.dyn.path(q, moved.u)[-1] - target
    assert inf(miss / shifted.dyn.scale) <= OPTIONS.endpoint_tol
