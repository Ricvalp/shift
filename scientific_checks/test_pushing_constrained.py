"""User-run only. Execute the exact planar pushing plant and both PATCH paths."""

from dataclasses import replace

import numpy as np
import pytest

from rechunk.geometry.options import Options
from rechunk.recovery import pushing
from rechunk.recovery.transport import BoundedSystem, correct, dynamics

OPTIONS = Options(endpoint_tol=1e-6, max_step=0.25, max_steps=128, max_retries=8)


def _case(first):
    # No contact. Every action affects pusher position by dt * action,
    # leaving six redundant endpoint rows. Work in physical units here.
    dyn = dynamics(pushing)
    x = np.zeros(8)
    x[0] = -1.0
    p0 = np.zeros((4, 2))
    p1 = p0 + [-0.06, 0.05]
    block = np.zeros((16, 2))
    block[0] = [first, -first]
    anchor, query = (dyn.path(x, p)[-1] for p in (p0, p1))
    return dyn, anchor, query, block, (x, p0, p1)


def test_same_interior_solution_and_cost():
    dyn, anchor, query, block, source = _case(0.0)
    args = (dyn, anchor, query, block)
    smooth = correct(*args, "lift", source=source, options=OPTIONS)
    result = correct(*args, "constrained", source=source, options=OPTIONS)
    assert smooth.ok and result.ok, (smooth.reason, result.reason)
    np.testing.assert_array_equal(result.u, smooth.u)
    log = result.diagnostics
    assert not log["bounded_attempted"] and log["active_bounds"] == 0
    assert log["min_slack"] > 0
    for key in ("model_calls", "derivative_calls", "accepted_steps", "rejected_steps"):
        assert log[key] == smooth.diagnostics[key]


def _free_motion_solution(dyn, anchor, query, block):
    """Independent equality solve conditional on the first two faces.

    In free motion each component is linear. The unconstrained path hits
    the first command's bound, then remains on it. KKT equations for
    cumulative displacement give the same solution as the path integral.
    """
    dt, n = pushing.DT, len(block)
    out = block.copy()
    for axis, sign in enumerate((1, -1)):
        # Change in normalized pre-action pusher position from physical du.
        L = np.tril(np.ones((n, n)), -1) * dt / dyn.scale[axis]
        shift = query[axis] - anchor[axis]
        M = np.eye(n) / dyn.limit**2 + L.T @ L
        mixed = L.T @ np.full(n, shift / dyn.scale[axis])
        # Exact terminal pusher position and the assumed active box face.
        A = np.vstack((np.ones(n), np.eye(n)[0]))
        b = [-shift / dt, sign * dyn.limit - block[0, axis]]
        kkt = np.block([[M, A.T], [A, np.zeros((2, 2))]])
        z = np.linalg.solve(kkt, np.r_[-mixed, b])
        assert z[-1] * sign > 0
        out[:, axis] += z[:n]
    assert np.abs(out[1:]).max() < dyn.limit
    return out


def test_recover_at_two_active_faces():
    dyn, anchor, query, block, source = _case(0.245)
    args = (dyn, anchor, query, block)
    smooth = correct(*args, "lift", source=source, options=OPTIONS)
    assert smooth.reason == "bounds" and smooth.u is None
    result = correct(*args, "constrained", source=source, options=OPTIONS)
    assert result.ok, result.diagnostics
    log = result.diagnostics
    assert log["bounded_attempted"] and log["smooth_reason"] == "bounds"
    assert log["entries"] == log["active_bounds"] == 2 and log["releases"] == 0
    assert log["min_slack"] == pytest.approx(0.0, abs=1e-12)
    assert np.max(np.abs(result.u)) <= dyn.limit
    expected = _free_motion_solution(dyn, anchor, query, block)
    np.testing.assert_allclose(result.u, expected, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        dyn.path(query, result.u)[-1], dyn.path(anchor, block)[-1], rtol=0, atol=1e-10
    )


def test_unsatisfiable_velocity_box_has_no_label():
    dyn, anchor, query, block, source = _case(0.25)
    block[:, 0] = dyn.limit
    result = correct(dyn, anchor, query, block, "constrained", source=source, options=OPTIONS)
    assert result.u is None and not result.ok
    assert result.diagnostics["bounded_attempted"]
    assert result.reason == result.diagnostics["bounded_failure"] == "qp_infeasible"


def test_recovery_label_cost_includes_both_attempts_and_keeps_suffix():
    from rechunk.recovery.students import make_label

    dyn, _, _, block, (x, p0, p1) = _case(0.245)
    block[8:] = [0.05, 0.02]
    commands = np.vstack((p0, block))
    data = {"x": dyn.path(x, commands)[None], "u": commands[None]}
    cfg = dict(K=4, B=8, H=16, solver=vars(OPTIONS), suffix_tol=1e-3)
    spec = dict(time=0, id=1, condition="assisted", prefix=p1)
    label = make_label(cfg, data, dyn, spec, "constrained", key=1)
    assert label["accepted"], label
    np.testing.assert_array_equal(label["actions"][8:], block[8:])
    diag = label["diagnostics"]
    assert [a["reason"] for a in diag["attempts"]] == ["bounds", "ok"]
    for field in ("model_calls", "derivative_calls"):
        assert diag[field] == label["cost"][field] == sum(a[field] for a in diag["attempts"])


def test_extended_restart_reproduces_old_cap_then_completes():
    from rechunk.recovery.students import make_label

    dyn, anchor, query, block, (x, p0, p1) = _case(0.245)
    # Force at least 256 accepted steps to cover the unit interval. In
    # free motion the first component reaches its bound before halfway.
    options = replace(OPTIONS, max_step=1 / 256)
    cfg = dict(K=4, B=16, H=16, solver=vars(options), geometry="standard")
    commands = np.vstack((p0, block))
    data = {"x": dyn.path(x, commands)[None], "u": commands[None]}
    spec = dict(time=0, id=1, condition="assisted", prefix=p1)
    original = make_label(cfg, data, dyn, spec, "constrained", key=1)
    assert not original["accepted"]
    smooth, stopped = original["diagnostics"]["attempts"]
    assert stopped["accepted_steps"] == 128 and stopped["detail"]["detail"] == "accepted step limit"
    extended = make_label(dict(cfg, bounded_max_steps=512), data, dyn, spec, "constrained", key=1)
    assert extended["accepted"], extended
    diag = extended["diagnostics"]
    assert diag["bounded_progress"]["128"] == stopped["detail"]["s"]
    for key in ("reason", "accepted_steps", "rejected_steps", "model_calls", "derivative_calls"):
        assert diag["attempts"][0][key] == smooth[key]
    np.testing.assert_allclose(
        extended["actions"], _free_motion_solution(dyn, anchor, query, block), rtol=0, atol=1e-8
    )


def test_contact_prefix_and_moving_target_derivative():
    dyn = dynamics(pushing)
    x0, commands = pushing._reference()
    ref = dyn.path(x0, commands)
    i = int(np.flatnonzero(pushing.contact(ref))[0])
    x, p0 = ref[i], commands[i : i + 4]
    p1 = p0 + [0.01, -0.02]
    block = commands[i + 4 : i + 20]
    anchor, query = (dyn.path(x, p)[-1] for p in (p0, p1))
    target = dyn.path(anchor, block)[-1].copy()
    target[0] += 0.0005
    sys = BoundedSystem(dyn, anchor, query, block, target, "constrained", OPTIONS, (x, p0, p1))
    s, eps = 0.37, 1e-6
    h, dx = sys.prefix(s, tangent=True)
    np.testing.assert_allclose(h[1], dyn.path(x, p0 + s * (p1 - p0))[-1])
    z = sys.linearize(h, sys.expert, dx)
    a, b = [sys.values(sys.prefix(t), sys.expert) for t in (s - eps, s + eps)]
    np.testing.assert_allclose(z.dh_end, (b[1] - a[1]) / (2 * eps), rtol=1e-4, atol=2e-6)
    np.testing.assert_allclose(z.mixed, z.J.T @ ((b[0] - a[0]) / (2 * eps)), rtol=1e-4, atol=2e-6)
