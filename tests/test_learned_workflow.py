"""File handling, bookkeeping and selection checks on invented records only."""

import sys
from types import SimpleNamespace

import pytest

from experiments.pendulum_learned import evaluate, outputs, source, study
from experiments.pendulum_learned.report import METHODS
from rechunk.io import digest, encode, read_json, sha256, write_csv


def test_read_only_plan(tmp_path, monkeypatch, capsys):
    args = SimpleNamespace(only=None, plan=True, source=None, profile="full", out=tmp_path)
    meta = mock_meta()
    monkeypatch.setattr(study, "source_inputs", lambda *_: (meta, {}, {}))
    monkeypatch.setattr(study, "_work", lambda *_: pytest.fail("entered solver"))
    monkeypatch.setattr(study.tracking, "preflight", lambda *_: pytest.fail("entered tracking"))
    study.run(args)
    assert not list(tmp_path.iterdir())
    assert '"constrained_solves": 8400' in capsys.readouterr().out
    assert study._plan(meta, ["ccil"])["fits"] == []
    assert study._plan(meta, ["standard"])["baseline_attempts_per_model"] == 33600


def test_inputs_are_immutable(tmp_path):
    path = tmp_path / "input.jsonl"
    row = dict(start=0, method="lift")
    entry = dict(id="0", hash=digest([row]), value=[row])
    path.write_text(encode(entry) + "\n")
    expected = sha256(path)
    assert source.baseline_rows(path, 1, expected) == [row]
    assert sha256(path) == expected
    path.write_text(encode(dict(entry, id="1")) + "\n")
    with pytest.raises(ValueError, match="Changed"):
        source.baseline_rows(path, 1, expected)
    with pytest.raises(ValueError, match="Invalid archived"):
        source.baseline_rows(path, 1, sha256(path))
    path.write_text(encode(dict(entry, hash="bad")) + "\n")
    with pytest.raises(ValueError, match="Invalid archived"):
        source.baseline_rows(path, 1, sha256(path))


def test_replay_checks_keep_both_gates_distinct():
    r = dict(
        start=0,
        method="lift",
        horizon=1,
        restart=0,
        actions=[[3.0]],
        model_miss=0.1,
        model_valid=True,
        model_envelope_ok=True,
        valid=False,
        end_error=0.04,
        refined_miss=0.11,
        envelope_ok=True,
    )
    outputs.check_audits([r], 0.1)
    for change in (
        dict(actions=[[3.01]]),
        dict(actions=[[float("nan")]]),
        dict(valid=True),
        dict(model_miss=float("nan")),
        dict(model_envelope_ok=False),
        dict(valid=None),
    ):
        with pytest.raises(ValueError):
            outputs.check_audits([dict(r, **change)], 0.1)
    outputs.check_audits([dict(r, valid=None, audit_error="missing")], 0.1)


def test_control_pairing_uses_same_frozen_branch(tmp_path):
    controls = [dict(start=i, base_occupancy=0.2) for i in range(400)]
    path = tmp_path / "attempts.csv"
    write_csv(path, controls)
    archive = source.frozen_controls(path, sha256(path))
    raw = dict(start=0, actions=[[0]], base_occupancy=0.1, occupancy=0.2, delta=1)
    row = raw.copy()
    assert outputs.pair_controls([row], archive, dict(starts=[{"time": 2}]), 12) == [0]
    assert row["delta"] == 0 and row["raw_delta"] == 1 and row["base_occupancy"] == 0.2
    write_csv(path, [*controls, dict(start=0, base_occupancy=0.1)])
    with pytest.raises(ValueError, match="Inconsistent"):
        source.frozen_controls(path, sha256(path))


def test_playback_chosen_without_physical_outcomes():
    rows = [
        dict(start=i, method=m, horizon=h, first=True)
        for i, m, h in (
            (0, "shooting", 64),
            (0, "constrained", 16),
            (1, "shooting", 32),
            (1, "constrained", 32),
            (2, "lift", 16),
        )
    ]
    rows.append(dict(start=0, method="constrained", horizon=64, first=False, valid=True))
    assert [(r["start"], r["horizon"]) for r in outputs.examples(rows)] == [
        (1, 32),
        (1, 32),
        (2, 16),
    ]


def test_resume_preserves_completed_starts(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fixture")
    bank = dict(starts=[dict(start=i) for i in range(2)])
    args = (
        tmp_path,
        2,
        bank,
        None,
        None,
        None,
        None,
        False,
        SimpleNamespace(metrics=lambda *_: None),
    )
    seen = []

    def fake_results(pending, workers, context):
        for s in pending:
            seen.append(s["start"])
            if len(seen) == 2:
                raise RuntimeError("interrupted")
            yield [dict(method="fixture", start=s["start"])]

    monkeypatch.setattr(evaluate, "_pending", fake_results)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate.generate(*args)
    assert [r["start"] for r in evaluate.generate(*args)] == [0, 1]
    assert seen == [0, 1, 1]
    weights.write_bytes(b"other")
    with pytest.raises(ValueError, match="Frozen weights"):
        evaluate.generate(*args)


def mock_meta():
    kinds = ["ccil", "standard", "multistep"]
    return dict(
        group="test",
        source=dict(group="source", parents={"base": "example"}),
        comparison=dict(starts=400),
        profile="full",
        cfg=dict(kinds=kinds, horizons=[1, 2, 4, 8, 16, 32, 64], restarts=8, wm_updates=800),
        cells={f"learned-{k}": dict(kind=k) for k in kinds},
    )


def test_stage_verification_and_partial_report(tmp_path, monkeypatch):
    # Replace the entire scientific stage. Exercise lock/receipt handling only.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))
    monkeypatch.setattr(study, "source_inputs", lambda *_: (mock_meta(), {}, {}))
    calls = []

    def fake_stage(info, bank, data, out, workers, logger):
        calls.append(info["cell"])
        dummy = dict(
            epsilon=0.1, starts=[dict(start=0, episode_id=0, radius=1, one_step_status="missing")]
        )
        attempts = [
            dict(
                start=0,
                radius=1,
                one_step="missing",
                method=m,
                reason="unavailable",
                horizon=64,
                restart=0,
                first=False,
                model_valid=False,
                valid=False,
            )
            for m in METHODS
        ]
        outputs.save_cell(
            out, attempts, dummy, {}, None, dict(horizons=[64], restarts=1, frames=500), logger, {}
        )
        write_csv(out / "validation.csv", [dict(horizon=64)])

    monkeypatch.setattr(study, "_work", fake_stage)
    monkeypatch.setattr(outputs, "write_gallery", lambda *_: None)
    monkeypatch.setattr(outputs, "dynamics", lambda *_: None)
    args = SimpleNamespace(
        only=["ccil"],
        profile="full",
        source=None,
        out=tmp_path,
        wandb="disabled",
        workers=1,
        plan=False,
        resume=True,
    )
    study.run(args)
    assert len(read_json(tmp_path / "progress.json")["pending"]) == 2
    args.only = None
    study.run(args)
    assert calls == list(mock_meta()["cells"])
    assert "All three models completed" in (tmp_path / "report.md").read_text()
    (tmp_path / "learned-ccil" / "coverage.csv").write_text("changed")
    with pytest.raises(ValueError, match="Corrupt artifact"):
        study.run(args)


def test_recorded_target_and_separate_audit_are_passed_through(monkeypatch):
    """Use sentinel objects at both boundaries. No solver or dynamics calls."""
    import numpy as np

    data = dict(x=np.arange(12).reshape(1, 6, 2), u=np.arange(5).reshape(1, 5, 1))
    start = dict(episode=0, time=1, query=[-2, -3], start=0, radius=1, one_step_status="missing")
    bank = dict(epsilon=0.1, envelope=15.0)
    model = SimpleNamespace(distance=lambda *_: 0.25)
    truth, actions = object(), object()

    def mock_window(dyn, x, u, target, S, options):
        assert dyn is model and S == 3 and options.endpoint_tol == 1e-6
        assert x.tolist() == [2, 3] and target.tolist() == [8, 9] and u.tolist() == [[1], [2], [3]]

        def correct(q, mode):
            assert q.tolist() == start["query"] and mode == "constrained"
            return SimpleNamespace(u=actions, reason="ok", ok=True, diagnostics={})

        return SimpleNamespace(nominal=None, correct=correct)

    def mock_attempt(predicted, physical, q, x, u, v, info, eps, env, k):
        assert predicted is model and physical is truth and v is actions
        assert x[-1].tolist() == [8, 9] and eps == bank["epsilon"] and env == bank["envelope"]
        assert k == 2 and info["method"] == "constrained" and info["expert_model_miss"] == 0.25
        return dict(info, model_valid=True, valid=False)

    monkeypatch.setattr(evaluate, "Window", mock_window)
    monkeypatch.setattr(evaluate.swing, "_attempt", mock_attempt)
    row = evaluate.constrained_attempt(
        start, bank, data, model, truth, dict(K=2, solver=dict(endpoint_tol=1e-6)), 3
    )
    assert row["first"] and not row["valid"]
