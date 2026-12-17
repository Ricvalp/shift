"""Riccardo only. Small CPU torch integrations, including real optimizer updates.

No external dataset required. These tests are deliberately outside default discovery.
"""

import random
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from rechunk.design import resolve
from rechunk.geometry import Options, solve
from rechunk.geometry.derivatives import Derivatives
from rechunk.geometry.system import System
from rechunk.io import digest, read_json, write_json
from rechunk.pusht.records import Episode
from rechunk.study import training
from rechunk.study.ccil import predecessor
from rechunk.study.coordinates import Scale, errors
from rechunk.study.models import World, frozen, rollout, sample
from rechunk.study.policy_data import PolicyDemonstration
from rechunk.study.post import post
from rechunk.study.teachers import Teachers
from rechunk.tracking import Tracker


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


def test_frozen_wm_shift_jvp_and_anchor():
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
    path = rollout(net, h.numpy(), np.vstack((prefix, block)))
    # Feasibility is a primal replay identity, even when the untrained model's
    # endpoint derivative is too close to the rank cutoff to use in a solve.
    options = Options()
    weights = np.full((len(block), 14), 1 / len(block))
    ad = Derivatives(net, h.numpy(), prefix, prefix, weights, "cpu", options.jac_chunk, {})
    system = System(ad, block, np.arange(12), None, options, "lift", [])
    np.testing.assert_array_equal(system.target, path[-1])
    expected = np.column_stack((path[len(prefix) : -1], block)) / np.sqrt(len(block))
    np.testing.assert_allclose(system.anchor, expected.ravel(), rtol=0, atol=1e-14)
    system.validate(1.0, block)
    assert system.log["endpoint_error"] == system.log["objective"] == 0
    assert all(p.grad is None for p in net.parameters())


def _controllable_world():
    """Set World weights so the next observation is (previous action, older pose[:3])."""
    net = World(10).eval().double().requires_grad_(False)
    first, second, third, output = [m for m in net.net if isinstance(m, torch.nn.Linear)]
    # World adds the predicted residual to the current observation. Encode
    # the desired difference d as (d, -d) through each hidden layer using
    # SiLU(d) - SiLU(-d) = d. This still exercises the real model and AD.
    inputs = torch.eye(14, dtype=torch.float64)
    delta = inputs[[10, 11, 0, 1, 2]] - inputs[5:10]
    identity = torch.eye(5, dtype=torch.float64)
    recover = torch.cat((identity, -identity), dim=1)
    for layer in (first, second, third, output):
        layer.bias.zero_()
    first.weight.copy_(torch.cat((delta, -delta)))
    for layer in (second, third):
        layer.weight.copy_(torch.cat((recover, -recover)))
    output.weight.copy_(recover)
    return net


@pytest.mark.parametrize("method", ("lift", "direct", "fixed"))
def test_frozen_wm_full_rank_noop(method):
    net = _controllable_world()
    rng = np.random.default_rng(512)
    prefix, block = rng.normal(size=(4, 2)), rng.normal(size=(8, 2))
    h = rng.normal(size=12)
    # These are twelve distinct scalar components of the sixteen commands.
    target = np.r_[block[5], block[3], block[1, 0], block[6], block[4], block[2, 0], block[7]]
    res = solve(net, h, prefix, prefix, block, method)
    assert res.ok, res.diagnostics
    assert res.diagnostics["rank"] == 12 and res.diagnostics["nullity"] == 4
    assert res.diagnostics["endpoint_error"] == 0
    assert res.diagnostics["objective"] == 0
    np.testing.assert_array_equal(res.u, block)
    np.testing.assert_allclose(res.diagnostics["target"], target, rtol=0, atol=1e-12)
    assert all(p.grad is None for p in net.parameters())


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

    # Deliberately consume the global RNGs during history replay and live updates.
    # A retry with tracking enabled must agree with the untracked run bit for bit.
    def observe(values):
        random.random()
        np.random.random()
        torch.rand(1)

    run = Mock(summary={})
    run.log.side_effect = observe
    tracker = Tracker(run, None)
    training.train(config, interrupted, 32, "cpu", [episode], tracker=tracker)
    assert not tracker.failed
    assert run.summary["base/restored_step"] == 2
    assert [c.args[0]["base_update"] for c in run.log.call_args_list] == [1, 2, 3, 4]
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
    assert a["curve"] == b["curve"] and a["rng"]["python"] == b["rng"]["python"]
    for left, right in zip(a["rng"]["numpy"], b["rng"]["numpy"], strict=True):
        np.testing.assert_equal(left, right)
    np.testing.assert_array_equal(a["original_counts"], b["original_counts"])


def test_training_metrics_match_budget_and_checkpoint(tmp_path, episode, config):
    # A single invented example checks reporting arithmetic only.
    cfg = dict(config, checkpoint=10, wm_steps=5, post_steps=5)
    wm = training.train(cfg, tmp_path / "wm", 1, "cpu", [episode], validation=[episode])
    assert [r["step"] for r in wm["curve"]] == [1, 2, 4, 5]
    assert [r["interval_updates"] for r in wm["curve"]] == [1, 1, 2, 1]
    assert [r["step"] for r in wm["curve"] if "validation" in r] == [5]
    assert wm["choice"] == wm["log"][0]["best_update"] == 5
    base = tmp_path / "base"
    training.train(cfg, base, 2, "cpu", [episode])
    extra = (np.array([episode.history(2)]), episode.actions[2:18][None])
    report = training.train(
        cfg,
        tmp_path / "augmented",
        3,
        "cpu",
        [episode],
        parent=base / "model.pt",
        extra=extra,
        arm="natural.attempt.lift",
    )
    for row in report["curve"]:
        assert row["added_seen"] == 1 and row["grad_l2"] >= 0
        assert row["added_total"] == row["original_total"] == row["step"] * 2
        assert row["loss"] == pytest.approx(
            (row["original_batch_loss"] + row["added_batch_loss"]) / 2, rel=2e-6
        )
        assert "validation" not in row


def test_all_clones_immutable_and_fallback(tmp_path, episode, config):
    base = tmp_path / "base"
    demo = PolicyDemonstration(episode, np.vstack((episode.actions, [400.0, 60.0])))
    report = training.train(config, base, 51, "cpu", [demo])
    assert report["original_windows"] == len(demo.actions) - config["H"] + 1
    assert report["scale"] == Scale.fit([demo]).json()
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
    post(config, dest, 81, "cpu", demo, base, [tmp_path])
    continued = read_json(dest / "models/bc/training.json")
    for field in (
        "scale",
        "original_windows",
        "demonstration_actions",
        "demonstration_observations",
    ):
        assert continued[field] == report[field]
    arms = read_json(dest / "arms.json")
    assert len(arms) == 22
    assert {row["model"] for k, row in arms.items() if k != "base"} == {"bc"}
    assert all(row["fallback"] for k, row in arms.items() if k not in ("bc", "base"))
    assert pre.read_bytes() == before
