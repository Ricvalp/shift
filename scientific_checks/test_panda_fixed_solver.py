"""Optional local MJX checks for the fixed-gripper diagnostic. No policy fitting."""

import numpy as np
import pytest

pytest.importorskip("mujoco.mjx")
pytest.importorskip("torch")

from experiments.panda import panda  # noqa: E402
from experiments.panda.fixed_dynamics import ScheduledArm  # noqa: E402
from experiments.panda.mjx_backend import Dynamics  # noqa: E402
from experiments.panda.study_data import B, K, native, reference  # noqa: E402
from experiments.panda.study_policy import native_step  # noqa: E402
from experiments.panda.study_teacher import defaults, solve_fixed  # noqa: E402
from rechunk.recovery.transport import sensitivities  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    m, ref = panda.model(), reference()
    return m, ref, Dynamics(m, native(m, ref, 0))


def check_finger(m, ref, t, u, path):
    d = native(m, ref, t)
    target = ref["ctrl"][t : t + len(u) + 1, 7]
    observed = [d.ctrl[7]]
    for cmd in u:
        native_step(m, d, cmd)
        observed.append(d.ctrl[7])
    np.testing.assert_array_equal(u[:, 7], ref["u"][t : t + len(u), 7])
    np.testing.assert_allclose(observed, target, atol=1e-14, rtol=0)
    np.testing.assert_allclose(path[:, 37], target, atol=1e-14, rtol=0)


@pytest.mark.parametrize("t", [40, 68, 88])
def test_scheduled_arm_replay_and_derivatives(scene, t):
    m, ref, dyn = scene
    x = dyn.encode(native(m, ref, t))
    commands = ref["u"][t : t + B]
    arm = ScheduledArm(dyn, commands[:, 7])
    u = commands[:, :7]
    path = arm.path(x, u)
    np.testing.assert_allclose(path, dyn.path(x, commands), atol=1e-12, rtol=0)
    check_finger(m, ref, t, arm.expand(u), path)
    A, F = arm.jac(path[:-1], u)
    assert A.shape == (B, 53, 53) and F.shape == (B, 53, 7)
    J = sensitivities(A, F)[-1, :, 53:] / dyn.scale[:, None]
    assert J.shape == (53, 7 * B)
    direction = np.zeros_like(u)
    direction[:, [1, 3]] = 0.1
    eps = 1e-4
    up, um = (arm.expand(u + sign * eps * direction) for sign in (1, -1))
    plus, cp = dyn.trace(x, up)
    minus, cm = dyn.trace(x, um)
    np.testing.assert_array_equal(cp, cm)
    np.testing.assert_array_equal(dyn.saturation(x, up), dyn.saturation(x, um))
    fd = dyn.residual(plus[-1], minus[-1]) / (2 * eps)
    assert np.linalg.norm(fd) > 1e-5
    assert np.linalg.norm(J @ direction.ravel() - fd) < 1e-5 * np.linalg.norm(fd)


@pytest.mark.parametrize("method", ["lift", "shooting"])
def test_fixed_gripper_approach_full_endpoint(scene, method):
    m, ref, dyn = scene
    t = 40
    x = dyn.encode(native(m, ref, t))
    expert = ref["u"][t : t + K + B]
    proposal = expert[:K].copy()
    proposal[:, 0] += 0.02
    cfg = defaults()
    result = solve_fixed(dyn, x, expert[:K], proposal, expert[K:], method, 1234, cfg)
    assert result.ok, result.diagnostics
    assert result.u.shape == (B, 8) and np.max(np.abs(result.u)) <= 1
    corrected = np.vstack((proposal, result.u))
    # Re-evaluate the entire command sequence with the full eight-input
    # backend independently of all seven-channel solver adapters.
    path = dyn.path(x, corrected)
    check_finger(m, ref, t, corrected, path)
    goal = dyn.path(x, expert)[-1]
    error = np.max(np.abs(dyn.residual(path[-1], goal)))
    assert error <= cfg["solver"]["endpoint_tol"]
    assert error == pytest.approx(result.diagnostics["endpoint_error"], abs=1e-12)
