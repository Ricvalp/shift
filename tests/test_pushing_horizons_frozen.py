"""Artificial trajectory, checkpoint and scheduler fixtures. No models or dynamics."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.pushing_horizons import __main__ as cli
from experiments.pushing_horizons import design, frozen
from rechunk.artifacts import Journal
from rechunk.io import read_json, seed


def test_separate_intersections_and_empty_bc():
    ids = [[], [1, 2, 3], [1, 2], [2, 3, 4], [1, 2], [1, 2], [2, 3], [2, 3]]
    data = {
        n: {"policy": n, "fallback": False, "ids": x}
        for n, x in zip(design.POLICIES, ids, strict=True)
    }
    design.validate_cohorts(data)
    for name in ("Matched PATCH", "Matched shooting"):
        data[name]["ids"] = [2, 3]
    with pytest.raises(ValueError, match="shared proposals"):
        design.validate_cohorts(data)


def test_validate_handoff_and_reject_permutation():
    cfg = {"phases": {"contact": 5}, "K": 4, "repeats": 1, "offsets": [0]}
    rows = [
        {"phase": "contact", "type": "controlled", "draw": 0, "dx": 0, "dy": 0},
        {"phase": "contact", "type": "natural", "draw": 0},
    ]
    groups = [
        ["nominal", 0, [{"phase": "reset", "type": "nominal", "draw": 0}]],
        ["contact", 9, rows],
    ]
    design.check_groups(groups, cfg)
    groups[1][1] = 13
    with pytest.raises(ValueError):
        design.check_groups(groups, cfg)
    groups[1][1] = 9
    rows.reverse()
    with pytest.raises(ValueError):
        design.check_groups(groups, cfg)


@pytest.mark.parametrize("k", [2, 8])
def test_rollout_starts_use_original_inputs_and_noise(tmp_path, monkeypatch, k):
    source, dest = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    dest.mkdir()
    (source / "policy.pt").write_bytes(b"fake")
    calls = []
    steps = 12
    x = np.zeros((2, steps + 1, 8))
    u = np.zeros((2, steps, 2))
    goal = np.zeros(3)
    np.savez(source / "eval-0.npz", x=x, u=u, goal=goal)
    rows = [{"state": [0] * 8, "phase": "reset", "type": "nominal", "draw": j} for j in range(2)]
    monkeypatch.setattr(frozen.pushing, "STEPS", steps)

    def deploy(policy, cfg, initial, n, key):
        calls.append((policy, cfg["K"], n, key))
        commands = u.copy()
        commands[:, min(k, 4)] = 0.1
        return initial, x.copy(), commands

    stub = SimpleNamespace(load=lambda *args: ({"step": 10}, "ema"), deploy=deploy)
    monkeypatch.setitem(sys.modules, "rechunk.recovery.students", stub)
    cfg = {"post_steps": 10, "K": 4}
    log = dest / "log.jsonl"

    def run():
        return frozen._evaluate(
            source, dest, cfg, 123, k, [("nominal", 0, rows)], x[0], goal, Journal(log)
        )

    fp, _, _ = run()
    run()
    assert calls == [("ema", k, steps, seed(123, "deploy", "nominal"))]
    assert cfg["K"] == 4
    (dest / "rollouts" / fp / "eval-0.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupt"):
        run()


@pytest.mark.parametrize("k", [2, 4, 8])
def test_prefix_and_nonfinite_guards(k):
    x = np.zeros((1, 10, 8))
    u = np.zeros((1, 9, 2))
    g = np.zeros(3)
    original = {"x": x.copy(), "u": u.copy()}

    def check():
        frozen.check_trace(x, u, g, np.zeros((1, 8)), g, 9, k, original)

    check()
    u[:, (8 if k == 4 else min(4, k) - 1)] = 0.01
    with pytest.raises(ValueError, match="prefix"):
        check()
    x[:, -1] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        check()


def test_study_phases_report_before_next_interval(tmp_path, monkeypatch):
    from experiments.pushing_horizons import report

    called = []
    root = tmp_path / "fresh"
    args = cli.arguments(
        ["stage1", "--out", str(root), "--seeds", "3322", "3321", "--wandb", "disabled"]
    )
    monkeypatch.setattr(design, "design", lambda *a: {"horizons": [4, 8, 2]})
    monkeypatch.setattr(design, "verify_code", lambda plan: None)

    def schedule(jobs, limit, changed):
        assert list(jobs) == [3321, 3322]
        called.append(("run", int(jobs[3321][-2])))
        changed([], dict.fromkeys(jobs, 0))

    monkeypatch.setattr(cli, "_schedule", schedule)
    monkeypatch.setattr(report, "collect", lambda root, plan, k: called.append(("report", k)))
    cli.execute(args)
    assert called == [(event, k) for k in (4, 8, 2) for event in ("run", "report")]
    assert read_json(root / "progress.json")["pending"] == []
    with pytest.raises(ValueError, match="resume"):
        cli.execute(args)


def test_partial_failure_is_not_a_completed_interval(monkeypatch):
    class Worker:
        def __init__(self, cmd, env):
            self.pid = cmd
            assert env["OMP_NUM_THREADS"] == "1"

        def poll(self):
            return 1 if self.pid == 2 else 0

    monkeypatch.setattr(cli.subprocess, "Popen", Worker)
    progress = []
    with pytest.raises(RuntimeError, match="3322"):
        cli._schedule(
            {3321: 1, 3322: 2, 3323: 3}, 2, lambda active, exits: progress.append((active, exits))
        )
    assert max(len(active) for active, _ in progress) == 2
    assert progress[-1] == ([], {3321: 0, 3322: 1, 3323: 0})
