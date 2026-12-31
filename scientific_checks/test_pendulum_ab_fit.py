"""Operator-run B2 training parity, restart and physical-coordinate tangent checks."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pendulum_ab import activations as ab
from rechunk.io import read_json
from rechunk.recovery import pendulum, pendulum_learning as original


@pytest.fixture
def toy():
    # 8 training rows, batch 12, 3 updates/log interval. At update 15 a
    # restart needs both a partially consumed permutation and the noise RNG.
    cfg = dict(pendulum.DEFAULTS, wm_width=6, batch=12, wm_updates=17, unroll=3)
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 0.1, size=(3, 5, 2))
    u = rng.normal(size=(3, 4, 1))
    data = dict(
        x=x[:2],
        u=u[:2],
        x_next=x[:2, 1:],
        valid_continuation=np.ones((2, 4), bool),
        val_x=x[2:],
        val_u=u[2:],
    )
    return cfg, data


@pytest.mark.parametrize("kind", ["standard", "multistep", "ccil"])
def test_relu_agrees_exactly_with_1a(toy, tmp_path, kind):
    cfg, data = toy
    a, b = tmp_path / "reference", tmp_path / "b2"
    frozen = original.fit(cfg, data, kind, 7, "cpu", a, None)
    model = ab.fit(cfg, data, kind, 7, "relu", b, None)
    assert (a / "learning.csv").read_bytes() == (b / "learning.csv").read_bytes()
    for k, v in frozen.net.state_dict().items():
        torch.testing.assert_close(v, model.step.__self__.net.state_dict()[k], rtol=0, atol=0)
    x, u = data["val_x"][0, :-1], data["val_u"][0]
    np.testing.assert_array_equal(model.step(x, u), frozen.step(x, u))
    for j1, j2 in zip(model.jac(x, u), frozen.jac(x, u), strict=True):
        np.testing.assert_array_equal(j1, j2)


def test_partial_restart_and_loader_guard(toy, tmp_path):
    cfg, data = toy
    args = (cfg, data, "ccil", 7, "silu")
    a, b = tmp_path / "continuous", tmp_path / "interrupted"
    ab.fit(*args, a, None)
    calls = []

    def log(i, row):
        assert i == row["updates"]
        calls.append(i)
        if i == 15:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        ab.fit(*args, b, SimpleNamespace(callback=lambda prefix: log))
    assert calls == [3, 6, 9, 12, 15]
    with pytest.raises(ValueError, match="resume"):
        ab.fit(cfg, data, "ccil", 7, "tanh", b, None)
    ab.fit(*args, b, SimpleNamespace(callback=lambda prefix: log))
    assert calls[-1] == 17
    assert (a / "learning.csv").read_bytes() == (b / "learning.csv").read_bytes()
    full, resumed = (torch.load(p / "model.pt", weights_only=True) for p in (a, b))
    for k, v in full["weights"].items():
        torch.testing.assert_close(v, resumed["weights"][k], rtol=0, atol=0)
    assert read_json(b / "fit.json")["final"]["examples"] == 17 * 12
    with pytest.raises(ValueError):
        original.load(cfg, "ccil", b)


@pytest.mark.parametrize("name", ab.ACTIVATIONS)
def test_projected_tangent_on_batch_and_broadcast(toy, tmp_path, name):
    cfg, data = toy
    wm = ab.fit(cfg, data, "standard", 7, name, tmp_path, None)
    wm = pickle.loads(pickle.dumps(wm))
    x = np.array([[0.7, -1.5], [2 * np.pi - 0.001, 1.5], [4.1, 0.0]])[::-1]
    u = np.array([0.75])
    jac = np.concatenate(wm.jac(x, u), axis=-1)
    eps = 1e-6
    cols = []
    for delta in np.eye(3) * eps:
        dx, du = delta[:2], delta[2:]
        cols.append((wm.step(x + dx, u + du) - wm.step(x - dx, u - du)) / (2 * eps))
    np.testing.assert_allclose(jac, np.stack(cols, axis=-1), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(jac[0], np.concatenate(wm.jac(x[0], u), axis=-1), atol=1e-12)
    wrap = [2 * np.pi, 0]
    np.testing.assert_allclose(wm.step(x + wrap, u), wm.step(x, u) + wrap, atol=2e-14)
