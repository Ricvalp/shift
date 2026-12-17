"""W&B boundary tests using invented histories and inert fakes only."""

import sys
import tomllib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rechunk import design, scheduler, tracking
from rechunk.__main__ import parser
from rechunk.io import ROOT, write_json
from rechunk.study.training_tracking import (
    log_arms,
    log_calibration,
    log_curve,
    log_model,
    log_start,
    series,
)


@pytest.fixture
def plan():
    cfg = design.resolve("pilot")
    return design.graph(
        "pilot", cfg, design.preview_selection(cfg), "cpu", source="fixture", deps={"test": "1"}
    )


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_json(
        tmp_path / "run.json",
        {
            "run_id": "stable",
            "parents": {"base": "digest"},
            "precision": "fixture",
            "command": ["PRIVATE"],
            "code": "plot-code",
            "paper": False,
            "dependencies": {"test": "report-environment"},
        },
    )
    fake = SimpleNamespace(
        Settings=lambda **k: k,
        __version__="fixture",
        init=Mock(side_effect=lambda **k: Mock(summary={})),
        Table=lambda columns, data: [dict(zip(columns, row, strict=True)) for row in data],
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_API_KEY", "SENSITIVE")
    monkeypatch.setenv("WANDB_PROJECT", "test-project")
    monkeypatch.setenv("WANDB_ENTITY", "test-team")
    return fake


def test_disabled_and_nontrain_stages_are_inert(monkeypatch, sdk, plan, tmp_path):
    monkeypatch.delenv("RECHUNK_WANDB", raising=False)
    monkeypatch.setenv("WANDB_MODE", "online")
    never = Mock(side_effect=AssertionError("SDK touched"))
    monkeypatch.setattr(tracking, "check_install", never)
    monkeypatch.setattr(tracking, "_start", never)
    selected = tracking.mode(parser().parse_args(["run", "a", "wm", "--all"]))
    assert selected == "disabled"
    tracking.preflight(selected)
    for task in (None, plan["rows"]["wm"][0]):
        with tracking.session(selected, plan, tmp_path, task=task) as tracker:
            assert tracker is None
    with tracking.session("online", plan, tmp_path, task=plan["rows"]["bank"][0]) as tracker:
        assert tracker is None
    never.assert_not_called()
    sdk.init.assert_not_called()
    assert not (tmp_path / "runs").exists()


def test_explicit_mode_and_slurm_propagation(monkeypatch, plan):
    monkeypatch.setenv("RECHUNK_WANDB", "offline")
    monkeypatch.setenv("WANDB_API_KEY", "SENSITIVE")
    for mode in (None, "disabled", "online"):
        flags = ["--wandb", mode] if mode else []
        args = parser().parse_args(["submit", "a", "diagnostic", "--resume", *flags])
        for stage in tracking.STAGES:
            argv = scheduler.commands(plan, stage, [0], args)
            assert argv[-3:] == [plan["manifest"], "resume", mode or "offline"]
            assert "SENSITIVE" not in repr(argv)
        assert scheduler.commands(plan, "bank", [0], args)[-1] == "resume"
    monkeypatch.setenv("RECHUNK_WANDB", "invalid")
    with pytest.raises(ValueError, match="RECHUNK_WANDB"):
        tracking.mode(SimpleNamespace())
    monkeypatch.setenv("WANDB_MODE", "offline")
    with pytest.raises(ValueError, match="conflicts"):
        tracking.preflight("online")
    monkeypatch.setenv("WANDB_RUN_ID", "shared")
    with pytest.raises(ValueError, match="WANDB_RUN_ID"):
        tracking.preflight("offline")


def test_optional_pin_without_import(monkeypatch):
    pin = (ROOT / "requirements-wandb.txt").read_text().strip()
    package = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert package["project"]["optional-dependencies"]["tracking"] == [pin]
    version = pin.split("==")[1]
    monkeypatch.setattr(tracking.metadata, "version", lambda k: version)
    assert tracking.check_install() == version
    monkeypatch.setattr(tracking.metadata, "version", lambda k: "wrong")
    with pytest.raises(ValueError, match="requirements-wandb.txt"):
        tracking.check_install()
    monkeypatch.setattr(
        tracking.metadata, "version", Mock(side_effect=tracking.metadata.PackageNotFoundError)
    )
    with pytest.raises(ValueError, match="requirements-wandb.txt"):
        tracking.check_install()


def _output(tmp_path):
    # The invented task directory is separate from the SDK spool.
    out = tmp_path / "task"
    out.mkdir(exist_ok=True)
    (out / "run.json").write_bytes((tmp_path / "run.json").read_bytes())
    return out


def test_attempts_group_by_manifest_and_failures_propagate(tmp_path, sdk, plan):
    out = _output(tmp_path)
    row = plan["rows"]["post"][0]
    with pytest.raises(TimeoutError), tracking.session("offline", plan, out, task=row) as first:
        raise TimeoutError("interrupted training")
    first.run.finish.assert_called_once_with(exit_code=1)
    with tracking.session("offline", plan, out, task=row) as retry:
        assert retry is not first
    retry.run.finish.assert_called_once_with(exit_code=0)
    with tracking.session("online", plan, out, through="physical") as report:
        assert report
    a, b, c = [call.kwargs for call in sdk.init.call_args_list]
    assert len({k["id"] for k in (a, b, c)}) == 3
    assert a["group"] == b["group"] == c["group"]
    assert c["job_type"] == "report-physical" and c["mode"] == "online"
    assert b["job_type"] == "post" and b["mode"] == "offline"
    assert b["config"]["task"] == row and b["config"]["run_id"] == "stable"
    assert b["project"] == "test-project" and b["entity"] == "test-team"
    assert b["settings"]["console"] == "off" and b["settings"]["disable_git"]
    assert b["save_code"] is False
    assert "PRIVATE" not in repr(b) and "SENSITIVE" not in repr(b)
    assert b["dir"] == str(tmp_path / "runs" / "tracking")


def test_sdk_errors_are_visible_without_leaking_or_masking(tmp_path, sdk, plan, capsys):
    out = _output(tmp_path)

    def failed(*args):
        raise RuntimeError("SENSITIVE")

    with tracking.session("offline", plan, out, through="eval") as tracker:
        tracker.send(failed)
        never = Mock()
        tracker.send(never)
        never.assert_not_called()
    tracker.run.finish.assert_called_once_with(exit_code=1)
    with (
        pytest.raises(ArithmeticError),
        tracking.session("offline", plan, out, through="eval") as tracker,
    ):
        tracker.run.finish.side_effect = RuntimeError("SENSITIVE")
        raise ArithmeticError("scientific failure")
    sdk.init.side_effect = RuntimeError("SENSITIVE")
    with tracking.session("offline", plan, out, through="eval") as tracker:
        assert tracker is None
    err = capsys.readouterr().err
    assert err.count("WARNING") == 3 and "SENSITIVE" not in err


def test_model_summary_history_and_aliases(sdk):
    run = Mock(summary={})
    history = [
        {"step": 1, "loss": 3.0, "validation": 0.2},
        {"step": 2, "loss": 1.0, "validation": 0.3},
    ]
    report = {
        "log": history,
        "choice": 1,
        "model": "checkpoint",
        "parent": None,
        "key": 1,
        "original_windows": 30,
        "added_counts": [],
        "demonstration_actions": None,
        "demonstration_observations": None,
    }
    log_start(run, sdk, "wm", 1, False)
    log_curve(run, sdk, "wm", history[:1])
    log_curve(run, sdk, "wm", history[1:])
    log_model(run, sdk, "wm", report)
    assert run.summary["wm/selected_validation"] == 0.2
    assert run.summary["wm/batch_loss_at_choice"] == 3
    assert [c.args[0]["wm_update"] for c in run.log.call_args_list] == [1, 2]
    arms = {
        "base": {"model": "base", "fallback": False},
        "bc": {"model": "bc", "fallback": False},
        "ccil": {"model": "bc", "fallback": True},
        "natural.attempt.lift": {"model": "hash", "fallback": False},
        "natural.paired.lift": {"model": "hash", "fallback": False},
    }
    prefix = series("post", "natural.attempt.lift")
    log_start(run, sdk, prefix, 2, True)
    log_curve(run, sdk, prefix, [{"step": 1, "added_seen": 5, "loss": 2.0}])
    assert run.log.call_args.args[0][f"{prefix}_update"] == 1
    assert run.summary[f"{prefix}/cached"]
    log_arms(run, sdk, arms, {"bc": "post_bc", "hash": prefix})
    payload = run.log.call_args.args[0]
    assert payload["post/unique_models"] == 2 and payload["post/fallback_arms"] == 1
    assert [r["curve"] for r in payload["post/arms"]] == [
        "base",
        "post_bc",
        "post_bc",
        prefix,
        prefix,
    ]


def test_heldout_calibration_uses_saved_strata(tmp_path, sdk):
    run = Mock()
    scores = {
        k: {"mean": 0.2, "rms": 0.3, "p95": 0.4}
        for k in ("norm_inf", "object_px", "pusher_px", "rad")
    }
    path = tmp_path / "calibration.json"
    write_json(
        path,
        {
            "counts": {"validation": 2},
            "limits": {"1": 0.77},
            "copy_max_error": 0.001,
            "scores": {"1": {"all": dict(n=5, over_limit=0, **scores), "free": {"n": 0}}},
        },
    )
    log_calibration(run, sdk, path)
    values = run.log.call_args.args[0]
    assert values["limits/1"] == 0.77 and values["validation/object_px_p95_h1"] == 0.4
    assert len(values["validation/errors"]) == 4
    assert [r["over_limit"] for r in values["validation/exceedances"]] == [0, None]


def test_saved_post_replays_unique_verified_histories(tmp_path, sdk, plan, monkeypatch):
    from rechunk.artifacts import transaction
    from rechunk.study.saved_tracking import publish

    out = tmp_path / "post"
    task = plan["rows"]["post"][0]
    meta = {"manifest": plan["manifest"], "task": task, "precision": "fixture"}
    hist = out / "models/bc/training.json"
    shared = {"model": "bc", "curve": "post_bc"}
    row = {"step": 1, "loss": 1.5}
    with transaction(out, task["id"], meta, {}, False):
        write_json(
            hist,
            {
                "log": [row],
                "curve": [row],
                "updates": 1,
                "choice": 1,
                "model": "checkpoint",
                "parent": "base",
                "added_counts": [],
                "key": 1,
                "original_windows": 2,
                "demonstration_actions": 3,
                "demonstration_observations": 4,
            },
        )
        write_json(
            out / "arms.json",
            {
                "base": {"model": "base", "fallback": False},
                "bc": dict(shared, fallback=False),
                "ccil": dict(shared, fallback=True),
            },
        )
    monkeypatch.setattr(tracking, "check_install", lambda: "fixture")
    run = Mock(summary={})
    sdk.init.side_effect = lambda **kwargs: run
    publish(plan, out, "offline")
    assert run.log.call_count == 2  # one update and the complete alias table
    assert run.log.call_args_list[0].args[0]["post_bc/loss"] == 1.5
    assert sdk.init.call_args.kwargs["config"]["saved_replay"]
    with pytest.raises(ValueError, match="another manifest"):
        publish(dict(plan, manifest="wrong"), out, "offline")
    with pytest.raises(ValueError, match="Figures"):
        publish(plan, out, "offline", figures=True)
    write_json(hist, {})
    with pytest.raises(ValueError, match="Corrupt artifact"):
        publish(plan, out, "offline")
    sdk.init.assert_called_once()


def test_saved_report_preflight_and_sdk_failure(tmp_path, sdk, plan, monkeypatch):
    from rechunk.artifacts import transaction
    from rechunk.study.saved_tracking import publish

    out = tmp_path / "report"
    meta = {
        "manifest": plan["manifest"],
        "through": "physical",
        "code": "report-code",
        "paper": False,
        "dependencies": {"fixture": "1"},
    }
    with transaction(out, "report", meta, {}, False):
        write_json(
            out / "diagnostics.json",
            {
                "through": "physical",
                "warnings": [],
                "acceptance": [],
                "physical": [],
                "shared_anchor_calls": 1,
                "shared_anchor_seconds": 2,
                "paired": [],
            },
        )
    monkeypatch.setattr(tracking, "check_install", lambda: "fixture")
    with pytest.raises(ValueError, match="Choose"):
        publish(plan, out, "disabled")
    sdk.init.assert_not_called()
    publish(plan, out, "offline")
    assert sdk.init.call_args.kwargs["config"]["report_dependencies"] == {"fixture": "1"}
    run = Mock()
    run.log.side_effect = TimeoutError()
    sdk.init.side_effect = lambda **kwargs: run
    with pytest.raises(RuntimeError, match="could not log"):
        publish(plan, out, "offline")
    run.finish.assert_called_once_with(exit_code=1)
