"""MJX integration and differentiation checks for the optional Panda environment."""

import numpy as np
import pytest

pytest.importorskip("mujoco.mjx")
pytest.importorskip("torch")

from experiments.panda import panda  # noqa: E402
from experiments.panda.mjx_backend import Dynamics  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    m = panda.model()
    with np.load(panda.DATA / "panda.npz") as archive:
        data = dict(archive)
    return m, data, Dynamics(m, panda.restore(m, data, 0, 0))


@pytest.mark.parametrize("t", [40, 68, 88])
def test_mjx_replay_and_contact_phases(scene, t):
    m, data, dyn = scene
    start = panda.restore(m, data, 0, t)
    x = dyn.encode(start)
    fields = dyn.decode(x)
    for name in panda.STATE_FIELDS:
        np.testing.assert_allclose(fields[name], getattr(start, name), rtol=0, atol=1e-15)
    u = data["action"][0, t : t + 8]
    path, fingers = dyn.trace(x, u)
    assert path.dtype == np.float64 and path.shape == (9, 53)
    assert fingers.dtype == bool and fingers.shape == (8, 4, 2)
    if t == 40:
        assert not fingers.any()
    elif t == 68:
        assert not fingers[0].any() and fingers[-1].all()
        # Check timing and left/right ordering against native substeps.
        # The right pad touches first, one substep before the left.
        cube = m.geom("box").id
        pads = [m.geom(side + "_finger_pad").id for side in ("left", "right")]
        native_contacts = []
        for cmd in u:
            start.ctrl[:] = np.clip(start.ctrl + 0.04 * cmd, *m.actuator_ctrlrange.T)
            for _ in range(4):
                panda.mj.mj_step(m, start)
                pairs = start.contact.geom
                touches = pairs[(pairs == cube).any(axis=1)]
                native_contacts.append([pad in touches for pad in pads])
        np.testing.assert_array_equal(fingers.reshape(-1, 2), native_contacts)
    else:
        assert fingers.all()
    # The native and MJX contact solvers need not be bitwise equivalent.
    # Check every servo and a physical bound on cube displacement.
    native = data["qpos"][0, t : t + 9, 9:12]
    assert np.max(np.linalg.norm(path[:, 9:12] - native, axis=1)) < 1e-4
    np.testing.assert_allclose(path[:, 30:38], data["ctrl"][0, t : t + 9], rtol=0, atol=1e-14)
    # Restarting at an intermediate state must reproduce the rest of the path.
    np.testing.assert_allclose(dyn.path(path[4], u[4:]), path[4:], rtol=0, atol=1e-12)


def test_both_clips_accumulate_in_the_physics_state(scene):
    m, data, dyn = scene
    x = dyn.encode(panda.restore(m, data, 0, 40))
    u = np.array([[2.0] * 8, [-2.0] * 8])
    path = dyn.path(x, u)
    expected = x[30:38]
    for y, cmd in zip(path[1:], u, strict=True):
        expected = np.clip(expected + 0.04 * np.clip(cmd, -1, 1), *m.actuator_ctrlrange.T)
        np.testing.assert_allclose(y[30:38], expected, atol=1e-15, rtol=0)
    np.testing.assert_array_equal(path, dyn.path(x, np.clip(u, -1.0, 1.0)))
    assert dyn.saturation(x, u)[0, 1, -1] == 1


@pytest.mark.parametrize("t", [40, 68, 88])
def test_command_jvp_through_four_substeps_and_contacts(scene, t):
    m, data, dyn = scene
    x = dyn.encode(panda.restore(m, data, 0, t))
    u = data["action"][0, t : t + 8]
    # The two arm channels stay away from servo bounds. Non-smooth contact
    # changes and clipping ties are audited separately from this unit check.
    du = np.zeros_like(u)
    du[:, [1, 3]] = 0.1
    eps = 1e-4
    plus, cp = dyn.trace(x, u + eps * du)
    minus, cm = dyn.trace(x, u - eps * du)
    np.testing.assert_array_equal(cp, cm)
    np.testing.assert_array_equal(dyn.saturation(x, u + eps * du), dyn.saturation(x, u - eps * du))
    path, J, dx = dyn.linearize(x, u)
    np.testing.assert_allclose(path, dyn.path(x, u), atol=1e-10, rtol=0)
    np.testing.assert_array_equal(dx, 0.0)
    assert J.shape == (9, 53, 64)
    for i, block in enumerate(J):
        np.testing.assert_array_equal(block[:, 8 * i :], 0.0)
    ad = (J @ du.ravel()) / dyn.scale
    fd = dyn.residual(plus, minus) / (2 * eps)
    assert np.linalg.norm(fd) > 0.1
    assert np.linalg.norm(ad - fd) < 1e-5 * np.linalg.norm(fd)
    # Splitting a rollout must propagate the influence of earlier commands.
    dv = J[4] @ du.ravel()
    tail, J_tail, transported = dyn.linearize(path[4], u[4:], dv)
    np.testing.assert_allclose(tail, path[4:], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        transported + J_tail @ du[4:].ravel(), J[4:] @ du.ravel(), atol=1e-9, rtol=1e-10
    )


def test_grasped_cube_rotation_and_per_step_jacobians(scene):
    m, data, dyn = scene
    # Use a lifted cube. A tilt of a flat cube resting on the ground can
    # change the supporting contact features even for an infinitesimal tilt.
    x = dyn.encode(panda.restore(m, data, 0, 88))
    u = data["action"][0, 88:96]
    dx = np.zeros_like(x)
    dx[12:15] = [0.3, 0.4, 0.5]
    states, J, v = dyn.linearize(x, u, dx)
    A, B = dyn.jac(states[:-1], u)
    assert A.shape == (8, 53, 53) and B.shape == (8, 53, 8)
    np.testing.assert_allclose(B[0], J[1, :, :8], atol=1e-12, rtol=0)
    np.testing.assert_allclose(A[0] @ dx, v[1], atol=1e-12, rtol=0)
    eps = 1e-4
    fd = dyn.residual(dyn.path(x + eps * dx, u), dyn.path(x - eps * dx, u)) / (2 * eps)
    assert np.linalg.norm(fd - v / dyn.scale) < 1e-5 * np.linalg.norm(fd)
