"""Riccardo only. Small CPU torch integrations, including real optimizer updates.

No external dataset required. These tests are deliberately outside default discovery.
"""

import numpy as np
import pytest
import torch

from rechunk.design import resolve
from rechunk.geometry import solve
from rechunk.io import digest, write_json, read_json
from rechunk.pusht.records import Episode
from rechunk.study import training
from rechunk.study.ccil import predecessor
from rechunk.study.coordinates import Scale, errors
from rechunk.study.models import World, rollout, frozen, sample
from rechunk.study.post import post
from rechunk.study.teachers import Teachers


@pytest.fixture
def config():
    return resolve(
        "pilot",
        dict(
            wm_steps=4,
            base_steps=4,
            post_steps=4,
            batch=4,
            warmup=1,
            checkpoint=2,
            screen=1,
            proposals=1,
        ),
    )


@pytest.fixture
def episode():
    rng = np.random.default_rng(42)
    obs = rng.normal(size=(26, 5))
    obs[:, :4] += 230
    return Episode(7, obs, rng.normal(size=(25, 2)) + 230, np.zeros(26, bool))


def test_angular_increment():
    first = np.zeros(12)
    second = first.copy()
    first[9], second[9] = 3.1, -3.1
    e = errors(first, second, Scale(np.zeros(7), np.ones(7)))
    assert e["rad"] < 0.1 and e["rad_s"] == pytest.approx(62.0)


def test_frozen_wm_shift_jvp_and_anchor(config):
    torch.manual_seed(1)
    net = World(20).eval().double().requires_grad_(False)
    cpu = torch.Generator().manual_seed(7)
    h, u, v = [torch.randn(n, dtype=torch.float64, generator=cpu) for n in (12, 2, 14)]
    y = net(h, u)
    torch.testing.assert_close(y[:5], h[5:10], rtol=0, atol=0)
    torch.testing.assert_close(y[-2:], u, rtol=0, atol=0)
    x = torch.cat((h, u))

    def call(x):
        return net(x[:12], x[12:])

    ad = torch.func.jvp(call, (x,), (v,))[1]
    eps = 1e-5
    torch.testing.assert_close(
        ad, (call(x + eps * v) - call(x - eps * v)) / (2 * eps), rtol=1e-6, atol=1e-9
    )
    rng = np.random.default_rng(512)
    prefix, block = rng.normal(size=(4, 2)), rng.normal(size=(8, 2))
    target = rollout(net, h.numpy(), np.vstack((prefix, block)))[-1]
    res = solve(net, h.numpy(), prefix, prefix, block)
    assert res.ok, res.diagnostics
    np.testing.assert_array_equal(res.u, block)
    np.testing.assert_allclose(res.diagnostics["target"], target, rtol=0, atol=1e-12)
    assert not any(p.grad is not None for p in net.parameters())


class Shift(torch.nn.Module):
    """An invertible older-slot map, with a retained-command effect on the suffix."""

    def forward(self, h, u):
        return torch.cat((h[5:10], h[:2] + u * 0.1 + h[-2:] * 0.02, h[2:5], u))


def test_ccil_observation_pair_and_real_command_suffix(config):
    net = Shift()
    net.requires_grad_(False).eval()
    net.register_parameter(
        "unused", torch.nn.Parameter(torch.zeros((), dtype=torch.float64), requires_grad=False)
    )
    h = np.arange(12, dtype=float) * 0.02
    expert, disturbed = np.array([0.1, 0.2]), np.array([0.16, 0.11])
    y = rollout(net, h, expert[None])[-1]
    pred, info = predecessor(net, h, disturbed, y, config)
    assert info["success"]
    np.testing.assert_array_equal(pred[5:], h[5:])
    actual = rollout(net, pred, np.stack([disturbed, expert]))
    np.testing.assert_allclose(actual[1, :10], y[:10], atol=1e-10)
    np.testing.assert_array_equal(actual[1, -2:], disturbed)
    assert not np.allclose(actual[2], rollout(net, y, expert[None])[-1])


def test_ccil_label_indexing(config, episode):
    teacher = Teachers.__new__(Teachers)
    teacher.cfg, teacher.ep, teacher.scale = config, episode, Scale.fit([episode])
    teacher.net = Shift().double().eval()
    teacher.net.register_parameter(
        "dummy", torch.nn.Parameter(torch.zeros((), dtype=torch.float64), requires_grad=False)
    )
    teacher.calls = 0
    teacher.limits = {"1": 1e4, "suffix_16": 1e4, "support": 1.0}
    teacher.support = lambda path, u: np.zeros(len(u))
    from rechunk.geometry import Options

    teacher.options = Options()
    log = {}
    label = teacher.ccil(dict(t=1, pair="test", noise=123), log, [])
    np.testing.assert_array_equal(label["chunk"][1:], episode.actions[6:21])
    np.testing.assert_array_equal(label["h"][5:], episode.history(5)[5:])
    assert len(log["suffix_per_step"]) == 15


def test_rng_and_checkpoint_resume(tmp_path, episode, config, monkeypatch):
    net_path = tmp_path / "uninterrupted"
    training.train(config, net_path, 32, "cpu", [episode])
    interrupted = tmp_path / "resumed"
    real_save = training.save

    def stop_after_checkpoint(path, data):
        real_save(path, data)
        if path.name == "resume.pt" and data["step"] == 2:
            raise TimeoutError("synthetic interrupt")

    with monkeypatch.context() as patch:
        patch.setattr(training, "save", stop_after_checkpoint)
        with pytest.raises(TimeoutError):
            training.train(config, interrupted, 32, "cpu", [episode])
    training.train(config, interrupted, 32, "cpu", [episode])
    a, b = [
        torch.load(p / "resume.pt", map_location="cpu", weights_only=False)
        for p in [net_path, interrupted]
    ]
    for key in ("weights", "ema"):
        for name, value in a[key].items():
            torch.testing.assert_close(value, b[key][name], rtol=0, atol=0)
    for k in ("noise", "cpu"):
        assert torch.equal(a["rng"][k], b["rng"][k])
    assert a["rng"]["sampler"] == b["rng"]["sampler"] and a["log"] == b["log"]
    np.testing.assert_array_equal(a["original_counts"], b["original_counts"])


def test_all_clones_immutable_and_fallback(tmp_path, episode, config):
    base = tmp_path / "base"
    training.train(config, base, 51, "cpu", [episode])
    pre = base / "model.pt"
    before = pre.read_bytes()
    model, scale = frozen(pre, config, "cpu")
    full = torch.load(pre, map_location="cpu", weights_only=True)
    for _ in range(2):
        original, ema = training.init(config, False, pre)
        for net, k in ((original, "weights"), (ema, "ema")):
            for name, value in net.state_dict().items():
                assert torch.equal(value, full[k][name])
    samples = sample(model, scale, [episode.history(0)] * 2, [3, 4], config["heun"])
    assert samples.shape == (2, 16, 2) and not np.array_equal(*samples)
    rows = []
    for condition, methods in [
        ("shared", ["ccil"]),
        ("natural", ["lift", "direct", "fixed"]),
        ("assisted", ["lift", "direct", "fixed"]),
    ]:
        for method in methods:
            rows.append(
                dict(
                    draw=0,
                    t=1,
                    id=digest([condition, method]),
                    method=method,
                    proposal=condition,
                    condition=condition,
                    accepted=False,
                )
            )
    write_json(tmp_path / "attempts.json", dict(rows=rows))
    dest = tmp_path / "post"
    post(config, dest, 81, "cpu", episode, base, [tmp_path])
    arms = read_json(dest / "arms.json")
    assert len(arms) == 22
    assert {row["model"] for k, row in arms.items() if k != "base"} == {"bc"}
    assert all(row["fallback"] for k, row in arms.items() if k not in ("bc", "base"))
    assert pre.read_bytes() == before
