"""Static plan, Slurm handoff and review gate tests. No scheduler or simulators."""

import sys
from types import SimpleNamespace

import pytest

from experiments.panda import study
from experiments.panda.study_protocol import EVAL, TRAIN
from experiments.peano import design, slurm, state
from rechunk.io import write_json


def args(profile):
    return SimpleNamespace(
        profile=profile,
        wandb="disabled",
        partition="gpuq",
        gpu_workers=4,
        max_parallel=12,
        no_video=False,
    )


@pytest.mark.parametrize(
    "profile,n,attempts,stages",
    [
        ("smoke", 1, 3, [1, 1, 3, 1, 12, 1]),
        ("pilot", 1, 24, [1, 1, 12, 1, 12, 1]),
        ("full", 5, 72, [1, 5, 180, 1, 60, 1]),
    ],
)
def test_banks_and_dependencies(tmp_path, profile, n, attempts, stages):
    plan = study.build(args(profile))
    write_json(tmp_path / "plan.json", plan)
    assert state.load(tmp_path, check_source=True) == plan
    assert [len(s["tasks"]) for s in plan["stages"]] == stages
    cfg = plan["config"]
    assert len(cfg["seeds"]) == n
    assert (
        sum(map(len, cfg["train_times"].values())) * cfg["train_draws"] * 2 + (profile == "smoke")
        == attempts
    )
    assert attempts % cfg["shards"] == 0
    assert set(EVAL.values()).isdisjoint(t for values in TRAIN.values() for t in values)
    deps = state.dependencies(plan)
    for task in plan["stages"][2]["tasks"]:
        assert deps[task["id"]] == (f"base/s{task['fit']}",)
    for task in plan["stages"][4]["tasks"]:
        assert deps[task["id"]] == (f"base/s{task['fit']}", "collection")
    assert len(deps["report"]) == n * 12
    assert len(deps["collection"]) == stages[2]
    assert len(design.batches(plan["stages"][4], plan["slurm"])) == n * 3


def test_peano_review_boundaries(tmp_path, monkeypatch):
    plan = study.build(args("pilot"))
    root = tmp_path / "pilot"
    submitted = []

    def mock(cmd, **kwargs):
        assert cmd[0] == "sbatch"
        submitted.append(cmd)
        return SimpleNamespace(stdout=str(len(submitted)))

    monkeypatch.setattr(slurm, "_environment", lambda _: None)
    monkeypatch.setattr(slurm, "_check_idle", lambda *a: None)
    monkeypatch.setattr(slurm, "subprocess", SimpleNamespace(run=mock, PIPE=-1))
    slurm.submit(root, plan, through="audit")
    assert len(submitted) == 1 and submitted[0][-4].endswith("panda.sbatch")
    assert "--cpus-per-task=8" in submitted[0]
    assert not any(s.startswith("--gres") for s in submitted[0])

    def save(root, cfg, task):
        write_json(root / task["id"] / "audit.json", dict(passed=True))

    state.execute(
        root,
        dict(plan["config"], run_id=plan["run_id"], device="cpu"),
        plan["stages"][0]["tasks"][0],
        {},
        save,
    )
    with pytest.raises(ValueError, match="explicit"):
        slurm.submit(root)
    slurm.submit(root, through="collection")
    assert len(submitted) == 4
    assert "--gres=gpu:h200:1" in submitted[1]
    assert "--dependency=afterok:2" in submitted[2]
    assert "--dependency=afterok:3" in submitted[3]
    assert state.load(root) == plan
    monkeypatch.setattr(sys, "argv", ["study", "resume", "--through", "report", "--out", str(root)])
    with pytest.raises(SystemExit):
        study.main()
    assert len(submitted) == 4


def test_review_failure_is_blocking(tmp_path):
    write_json(tmp_path / "audit/audit.json", dict(passed=False))
    with pytest.raises(ValueError, match="gate failed"):
        study.require_audit(tmp_path)


def test_pilot_and_full_keep_distinct_fits_same_solver_and_handoff_clock():
    a, b = (study.build(args(p))["config"] for p in ("pilot", "full"))
    assert set(a["seeds"]).isdisjoint(b["seeds"])
    assert a["teacher"] == b["teacher"]
    assert a["train_times"] == b["train_times"] == TRAIN
    assert a["inputs"] == b["inputs"]
    assert b["eval_draws"] * len(b["grid_mm"]) ** 2 * len(EVAL) == 600
