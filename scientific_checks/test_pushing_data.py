"""Numerical checks for the new compliant pushing plant and its learned models."""

import numpy as np
import pytest
import torch

from rechunk.io import read_json
from rechunk.recovery import pushing as p
from rechunk.recovery.pushing_learning import _predict, _windows


def _reference_path():
    x, u = p._reference()
    states = [x]
    for v in u:
        states.append(p.exact_step(states[-1], v))
    return np.stack(states), u


def _finite_difference(step, x, u, eps=1.0e-7):
    z = np.concatenate((x, u), -1)
    delta = eps * np.eye(10)
    probes = np.stack((z[..., None, :] + delta, z[..., None, :] - delta))
    vals = step(probes[..., :8], probes[..., 8:])
    return np.swapaxes((vals[0] - vals[1]) / (2 * eps), -2, -1)


def _assert_jacobian(step, jac):
    states, u = _reference_path()
    # Includes approach, one-disk and simultaneous contact, rotation and release.
    ids = [2, 16, 20, 36, 44, 60, 74]
    a, b = jac(states[ids], u[ids])
    fd = _finite_difference(step, states[ids], u[ids])
    np.testing.assert_allclose(np.concatenate((a, b), -1), fd, rtol=2e-5, atol=1e-7)
    for i, index in enumerate(ids):
        single_a, single_b = jac(states[index], u[index])
        np.testing.assert_allclose(a[i], single_a, atol=1e-12)
        np.testing.assert_allclose(b[i], single_b, atol=1e-12)


def test_free_motion_and_friction():
    x = np.array([-0.5, 0.15, 0.02, 0.10, 0.1, 0.10, -0.01, 2.0])
    u = np.array([0.1, 0.02])
    y = p.exact_step(x, u)
    np.testing.assert_allclose(y[:2], x[:2] + p.DT * u, atol=1e-15)
    np.testing.assert_allclose(y[5:], x[5:] * p.DECAY**p.SUBSTEPS)
    assert not p.contact(x)
    a, b = p.exact_jac(x, u)
    np.testing.assert_array_equal(b[2:], 0.0)
    np.testing.assert_array_equal(a[2:, :2], 0.0)
    np.testing.assert_allclose(b[:2], np.eye(2) * p.DT)


def test_force_and_torque_direction():
    x = np.zeros(8)
    # Pusher touching the left tip of the crossbar with 2 mm indentation.
    x[:2] = p.CENTERS[0] - np.array([p.RADIUS + p.PUSHER_RADIUS - 0.002, 0])
    assert p.contact(x)
    force, _ = p._wrench(x, np.array([0.1, 0.05]), False)
    assert force[0] > 0 and force[1] > 0 and force[2] < 0
    assert 0 < force[1] / force[0] < p.MU
    # Tangential velocity reversal flips friction but preserves normal force.
    other, _ = p._wrench(x, np.array([0.1, -0.05]), False)
    np.testing.assert_allclose(force[:2], other[:2] * np.array([1.0, -1.0]))
    assert p.penetration(x) == pytest.approx(0.002, abs=1e-12)


def _assert_equivariance(step):
    x, u = _reference_path()
    angle = 0.76
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])

    def transform(x):
        y = x.copy()
        for sl in (slice(2), slice(2, 4), slice(5, 7)):
            y[..., sl] = x[..., sl] @ rot.T
        y[..., :4] += (0.12, -0.46, 0.12, -0.46)
        y[..., 4] += angle
        return y

    np.testing.assert_allclose(
        transform(step(x[:-1], u)), step(transform(x[:-1]), u @ rot.T), rtol=1e-9, atol=1e-10
    )


def test_exact_jacobian_and_equivariance():
    _assert_jacobian(p.exact_step, p.exact_jac)
    _assert_equivariance(p.exact_step)


def test_reference_and_splits():
    tiny = {**p.DEFAULTS, "wm_episodes": 3, "val_episodes": 2}
    d = p.data(tiny, 113)
    larger = p.data({**tiny, "wm_episodes": 4}, 113)
    assert d["x"].shape == (3, p.STEPS + 1, 8)
    np.testing.assert_array_equal(d["x"], larger["x"][:3])
    np.testing.assert_array_equal(d["val_x"], larger["val_x"])
    assert not np.any((d["x"][:, None, 0] == d["val_x"][None, :, 0]).all(-1))
    for k in ("", "val_"):
        x, u = d[k + "x"], d[k + "u"]
        np.testing.assert_allclose(p.exact_step(x[:, :-1], u), x[:, 1:], atol=1e-14)
        assert np.max(np.abs(u)) <= p.ACTION_LIMIT
        assert np.max(p.penetration(x)) < 0.01
    x = d["x"][0]
    assert p.contact(x).any() and not p.contact(x[0])
    assert not p.success(x[0], d["goal"])
    assert p.success(x[-1], d["goal"])
    assert p.success(x[-1], d["goal"] + [0, 0, np.pi * 2])
    assert not p.success(x[-1], d["goal"] + [0, 0, np.pi])
    assert not p.success(x[-1], d["goal"] + [0.05, 0, 0])


def test_window_indices_and_rollout():
    # A perfect linear toy model whose input is deliberately changed at step 2.
    x = torch.arange(20).reshape(2, 10, 1).float()
    u = torch.ones(2, 9, 1)
    w, commands = _windows(x, u, 3)
    assert w.shape == (2, 7, 4, 1)
    assert commands.shape == (2, 7, 3, 1)
    torch.testing.assert_close(w[:, -1, -1], x[:, -1])
    sampled = w[:, 1].clone()
    sampled[:, 2] += 4
    teacher = _predict(torch.add, sampled, commands[:, 1], False)
    recursive = _predict(torch.add, sampled, commands[:, 1], True)
    torch.testing.assert_close(recursive, x[:, 2:5])
    torch.testing.assert_close(teacher[:, -1], x[:, 4] + 4)


@pytest.mark.parametrize("kind", ["standard", "multistep"])
def test_tiny_checkpoint_and_derivatives(kind, tmp_path):
    cfg = {
        **p.DEFAULTS,
        "wm_steps": 2,
        "wm_width": 8,
        "wm_batch": 2,
        "wm_horizon": 3,
        "wm_eval_every": 1,
    }
    states, u = _reference_path()
    fixture = {
        "x": states[None, 14:24],
        "u": u[None, 14:23],
        "val_x": states[None, 32:42],
        "val_u": u[None, 32:41],
    }
    events = []
    m = p.fit(cfg, fixture, kind, 42, "cpu", tmp_path, lambda i, row: events.append((i, row)))
    assert [i for i, _ in events] == [1, 2]
    selected = read_json(tmp_path / "validation.json")
    assert selected["best"]["validation_rmse"] == min(row["validation_rmse"] for _, row in events)
    restored = p.load(cfg, kind, tmp_path)
    assert not restored.net.training and all(not v.requires_grad for v in restored.net.parameters())
    prediction = restored.step(states[:-1], u)
    np.testing.assert_array_equal(prediction, m.step(states[:-1], u))
    np.testing.assert_allclose(prediction[:, :2], states[1:, :2], atol=1e-15)
    _assert_jacobian(restored.step, restored.jac)
    if kind == "multistep":
        _assert_equivariance(restored.step)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference mode"):
        restored.jac(states[24], u[24])

    def stop_after_checkpoint(update, metrics):
        assert update == 1
        raise InterruptedError

    with pytest.raises(InterruptedError):
        p.fit(cfg, fixture, kind, 42, "cpu", tmp_path / "retry", stop_after_checkpoint)
    with pytest.raises(ValueError, match="resume data"):
        p.fit(cfg, fixture, kind, 43, "cpu", tmp_path / "retry", None)
    retry = []
    resumed = p.fit(
        cfg, fixture, kind, 42, "cpu", tmp_path / "retry", lambda i, row: retry.append((i, row))
    )
    assert retry == events[1:]
    np.testing.assert_array_equal(prediction, resumed.step(states[:-1], u))
