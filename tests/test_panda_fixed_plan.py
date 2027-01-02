"""Simulate the audit, collection and dependent Peano submissions with no scheduler."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.panda import fixed_gripper, study
from experiments.peano import design, slurm, state
from rechunk.io import digest, read_json, write_json


def complete(root, plan, task, *, passed=True):
    cfg = dict(plan["config"], run_id=plan["run_id"], device="cpu")
    parents = {
        p: read_json(state.marker(root, p))["checksum"]
        for p in state.dependencies(plan)[task["id"]]
    }

    def save(root, cfg, task):
        name = {"audit": "audit", "collection": "s4320"}.get(task["stage"], "stub")
        write_json(root / task["id"] / f"{name}.json", {"passed": passed})

    state.execute(root, cfg, task, parents, save)


@pytest.fixture
def pilot(tmp_path, monkeypatch, request):
    root = tmp_path / "pilot"
    cfg = study.configuration("pilot", "disabled", False)
    deps = dict.fromkeys(("numpy", "scipy", "mujoco", "mujoco-mjx", "jax", "jaxlib"), "v1")
    monkeypatch.setattr(design, "software", lambda: dict(core="new", dependencies=deps.copy()))
    plan = dict(
        schema=design.SCHEMA,
        config=cfg,
        software=dict(core="old", dependencies=deps.copy()),
        stages=study.graph(cfg),
    )
    plan["run_id"] = digest(plan)
    write_json(root / "plan.json", plan)
    for stage in plan["stages"]:
        for task in stage["tasks"]:
            complete(root, plan, task, passed=getattr(request, "param", True))
        if stage["name"] == "collection":
            break
    return root


def build(root):
    return fixed_gripper.build(root, root.parent / "fixed", wandb="disabled", max_parallel=12)


def test_paired_plan_and_resubmission(pilot, monkeypatch):
    snapshot = state.files(pilot)
    plan = build(pilot)
    root = pilot.parent / "fixed"
    cfg = plan["config"]
    assert cfg["fixed_source"]["run_id"] == state.load(pilot)["run_id"]
    assert cfg["profile"] == "fixed-gripper-pilot"
    assert [s["name"] for s in plan["stages"]] == ["inputs", "teacher", "report"]
    assert len(state.dependencies(plan)["report"]) == 12
    submitted = []

    def fake(cmd, **kwargs):
        assert cmd[0] == "sbatch" and cmd[-4].endswith("panda.sbatch")
        assert not any(opt.startswith("--gres") for opt in cmd)
        submitted.append(cmd)
        return SimpleNamespace(stdout=str(len(submitted)))

    monkeypatch.setattr(slurm, "_environment", lambda _: None)
    monkeypatch.setattr(slurm, "_check_idle", lambda *_: None)
    monkeypatch.setattr(slurm, "subprocess", SimpleNamespace(run=fake, PIPE=-1))
    slurm.submit(root, plan, through="report")
    assert len(submitted) == 3
    assert "--array=0-11%12" in submitted[1] and "--cpus-per-task=8" in submitted[1]
    assert "--dependency=afterok:1" in submitted[1]
    assert "--dependency=afterok:2" in submitted[2]
    complete(root, plan, plan["stages"][0]["tasks"][0])
    complete(root, plan, plan["stages"][1]["tasks"][0])
    slurm.submit(root, through="report")
    assert len(submitted) == 5
    assert "--array=0-10%11" in submitted[3]
    assert "--dependency=afterok:4" in submitted[4]
    assert state.files(pilot) == snapshot


def test_rejects_mismatched_environment_or_overlap(pilot):
    software = design.software()
    software["dependencies"]["jax"] = "v2"
    with pytest.raises(ValueError, match="jax"):
        fixed_gripper.inspect_parent(pilot, software)
    for root in [pilot, pilot.parent, pilot / "child"]:
        with pytest.raises(ValueError, match="separate"):
            fixed_gripper.build(pilot, root, wandb="disabled", max_parallel=1)


@pytest.mark.parametrize("pilot", [False], indirect=True)
def test_rejects_failed_parent_audit(pilot):
    with pytest.raises(ValueError, match="gate failed"):
        build(pilot)


@pytest.mark.parametrize("key", ["collection", "base/s4320", "teacher/s4320/shooting/0"])
def test_requires_all_parent_artifacts(pilot, key):
    (pilot / key / "unexpected.txt").write_text("extra")
    with pytest.raises(ValueError, match="Changed or missing artifacts"):
        build(pilot)
    state.marker(pilot, key).unlink()
    with pytest.raises(ValueError, match="Missing completed input"):
        build(pilot)


@pytest.fixture
def jobs():
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    from experiments.panda import fixed_jobs

    return fixed_jobs


def test_rebuild_uses_the_same_arms_and_fresh_handoffs(jobs, monkeypatch):
    cfg = study.configuration("pilot", "disabled", False)
    rng = np.random.default_rng(42)
    ref = dict(u=rng.uniform(-1, 1, (110, 8)), ctrl=np.zeros((111, 8)))
    old = [
        dict(
            id=f"s4320-t{t}-{draw}-{kind}",
            phase=phase,
            t=t,
            q=t + 4,
            kind=kind,
            prefix=rng.uniform(-1, 1, (4, 8)),
            requested_mm=[0, 0],
            state="old",
            obs="old",
            unchanged="old",
            results={},
        )
        for phase, times in cfg["train_times"].items()
        for t in times
        for draw in range(cfg["train_draws"])
        for kind in ("natural", "assisted")
    ]
    baseline = digest(old)
    monkeypatch.setattr(jobs, "native", lambda *_: None)
    monkeypatch.setattr(jobs, "Chart", lambda *_: None)

    def observe(m, ref, chart, row):
        assert not {"obs", "state", "unchanged", "results"}.intersection(row)
        return dict(row, state=dict(ctrl=ref["ctrl"][row["q"]]), obs="new", unchanged="new")

    monkeypatch.setattr(jobs.collection, "observe", observe)
    fixed = jobs.rebuild(None, ref, old, 4320, cfg)
    assert len(fixed) == 24 and digest(old) == baseline
    for a, b in zip(old, fixed, strict=True):
        assert a["id"] == b["id"] and b["obs"] == b["unchanged"] == "new"
        np.testing.assert_array_equal(b["prefix"][:, :7], a["prefix"][:, :7])
        np.testing.assert_array_equal(b["original_finger"], a["prefix"][:, 7])
        np.testing.assert_array_equal(b["prefix"][:, 7], ref["u"][a["t"] : a["q"], 7])
    with pytest.raises(ValueError, match="complete"):
        jobs.rebuild(None, ref, [old[0], *old[:-1]], 4320, cfg)
    old[0]["t"] += 1
    with pytest.raises(ValueError, match="timing"):
        jobs.rebuild(None, ref, old, 4320, cfg)


def test_initial_report_preserves_matrix_condition_and_variant(jobs, tmp_path, monkeypatch):
    bank = [dict(id="sample", phase="lift", kind="natural")]
    pair = {
        "original": dict(reason="ok", condition=19.25, group_residuals={"arm_target": 0.1}),
        "fixed": dict(reason="unstable_rank", condition=None, group_residuals=None),
    }
    monkeypatch.setattr(jobs.collection, "read_records", lambda _: {"sample": {"initial": pair}})
    log = SimpleNamespace(metrics=lambda *_: None)
    jobs.initial_report(tmp_path, dict(shards=1, train_times=["lift"]), 4320, tmp_path, bank, log)
    with (tmp_path / "initial.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["variant"], r["condition"]) for r in rows] == [("original", "19.25"), ("fixed", "")]
    assert rows[0]["residual_arm_target"] == "0.1" and rows[1]["residual_arm_target"] == ""
    assert read_json(tmp_path / "initial.json") == {"sample": pair}


def test_independent_replay_protects_finger_and_all_terminal_rows(jobs, monkeypatch):
    from experiments.panda import study_teacher

    ref = {"u": np.zeros((12, 8))}
    prefix = np.zeros((4, 8))
    prefix[0, 0] = 0.1
    row = dict(id="sample", t=0, q=4, prefix=prefix)
    result = SimpleNamespace(ok=True, reason="ok", u=np.zeros((8, 8)), diagnostics={})
    monkeypatch.setattr(study_teacher, "solve_fixed", lambda *a, **k: result)
    monkeypatch.setattr(jobs.collection, "native", lambda *_: None)

    def path(x, u):
        z = np.zeros((13, 53))
        z[-1, -1] = u[0, 0]
        return z

    dyn = SimpleNamespace(encode=lambda _: np.zeros(53), path=path, residual=lambda x, y: x - y)
    for finger, issue in [(0.01, "finger"), (0.0, "endpoint")]:
        result.u[5, 7] = finger
        with pytest.raises(ValueError, match=issue):
            jobs.collection.attempt(
                None, ref, dyn, row, ["shooting"], study_teacher.defaults(), fixed_gripper=True
            )


def test_local_source_path_stays_out_of_tracking_config(pilot, jobs, monkeypatch):
    from contextlib import nullcontext

    from rechunk.recovery import telemetry

    plan = build(pilot)
    cfg = dict(plan["config"], run_id=plan["run_id"])
    tags = {}

    def capture(mode, task, out, group, stage, tracked):
        tags.update(tracked)
        return nullcontext()

    monkeypatch.setattr(telemetry, "session", capture)
    monkeypatch.setattr(jobs, "dispatch", lambda *args: None)
    study.run(pilot.parent / "fixed", cfg, plan["stages"][0]["tasks"][0])
    assert cfg["fixed_source"]["root"] == str(pilot)
    assert "root" not in tags["cfg"]["fixed_source"]
    assert tags["cfg"]["fixed_source"]["receipt"] == cfg["fixed_source"]["receipt"]
    assert tags["run_name"].startswith("panda-fixed-gripper-pilot-")
