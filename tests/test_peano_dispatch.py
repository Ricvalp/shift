"""No scheduler calls, training, rendering, simulator or tracker. All results are fabricated."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.peano import design, slurm, state, worker
from experiments.peano.__main__ import parser
from rechunk.io import digest, read_json, write_json


def _plan(*flags):
    return design.build(parser().parse_args(["plan", *flags]))


@pytest.mark.parametrize(
    "study,lens",
    [
        ("pushing", [5, 400, 110, 1]),
        ("pendulum", [1, 1, 10, 200, 1, 240, 1]),
        ("k8", [15, 240, 160, 1]),
    ],
)
def test_graph_and_bundles(study, lens, tmp_path):
    p = _plan(study, "--profile", "full")
    assert [len(s["tasks"]) for s in p["stages"]] == lens
    write_json(tmp_path / "plan.json", p)
    assert state.load(tmp_path, check_source=True) == p
    for stage in p["stages"]:
        batches = design.batches(stage, p["slurm"])
        assert [x for chunk in batches for x in chunk] == [t["id"] for t in stage["tasks"]]
        assert max(map(len, batches)) <= (4 if stage["gpu"] else 16)
    if study == "pendulum":
        assert not any(t["gpu"] for t in p["stages"])


def test_confirm_grid_and_cli_guardrails():
    flags = [
        "pushing",
        "--profile",
        "full",
        "--confirm",
        "--geometries",
        "pose",
        "--horizons",
        "16",
    ]
    p = _plan(*flags)
    assert p["config"]["seeds"] == list(range(4321, 4326))
    assert len(p["stages"][2]["tasks"]) == 190
    own = _plan(*flags, "--shooting-horizon", "8")
    assert [len(s["tasks"]) for s in own["stages"]] == [15, 420, 205, 1]
    assert all(t["method"] == "shooting" for t in own["stages"][2]["tasks"] if t["B"] == 8)
    assert _plan(*flags, "--shooting-horizon", "16") == p
    for bad in [
        flags + ["--seeds", "3322"],
        ["pushing", "--shooting-horizon", "16"],
        ["pushing", "--confirm"],
        ["k8", "--shards", "13"],
        ["pendulum", "--horizons", "8"],
        ["pushing", "--seeds", "2", "2"],
    ]:
        with pytest.raises(ValueError):
            _plan(*bad)


def test_submit_multiple_arrays_and_afterok(tmp_path, monkeypatch):
    plan = _plan(
        "pushing",
        "--partition",
        "aiq",
        "--cpu-partition",
        "gpuq",
        "--gpu-workers",
        "3",
        "--cpu-workers",
        "14",
        "--max-parallel",
        "2",
    )
    captured = []

    def mock(cmd, **kwargs):
        captured.append(cmd)
        return SimpleNamespace(stdout=f"{1000 + len(captured)};peano\n")

    monkeypatch.setattr(slurm.subprocess, "run", mock)
    monkeypatch.setattr(slurm, "MAX_ARRAY_SIZE", 3)
    jobs = slurm.launch(tmp_path, plan, {})
    assert len(jobs["teacher"]) == 2 and len(jobs["student"]) == 3
    for cmd in captured:
        assert cmd[:2] == ["sbatch", "--parsable"]
        selection = read_json(Path(cmd[-2]))
        assert digest(selection) == cmd[-1]
        gpu = selection["stage"] in ("inputs", "student")
        assert ("--gres=gpu:b200:1" in cmd) == gpu
        assert ("--partition=aiq" in cmd) == gpu
        assert ("--partition=gpuq" in cmd) != gpu
        assert len(selection["packs"]) <= 3
        if selection["stage"] == "student":
            assert "--dependency=afterok:1002:1003" in cmd
            assert "--kill-on-invalid-dep=yes" in cmd
    assert "--array=0-2%2" in captured[1]
    assert "--dependency=afterok:1004:1005:1006" in captured[-1]
    assert sorted(slurm.history(tmp_path)) == [str(i + 1001) for i in range(len(captured))]


def test_resume_avoids_live_orphan(tmp_path, monkeypatch):
    plan = _plan("pendulum")
    name = slurm._job_prefix(tmp_path, plan) + "base"

    def mock(cmd, **kwargs):
        return SimpleNamespace(stdout=f"472|{name}\n")

    monkeypatch.setattr(slurm.subprocess, "run", mock)
    with pytest.raises(ValueError, match="queued"):
        slurm._check_idle(tmp_path, plan)
    slurm._check_idle(tmp_path / "second", plan)


def test_worker_rejects_bad_inputs_and_unallocated_launch(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="allocation"):
        worker.bundle(tmp_path, "", None, 0)
    monkeypatch.setenv("SLURM_JOB_ID", "000")
    path = tmp_path / "selection.json"
    write_json(path, {"packs": [["placeholder"]]})
    with pytest.raises(ValueError, match="Changed submission"):
        worker.bundle(tmp_path, path, "invalid", 0)


def test_resume_reuses_success_and_checks_ancestor_files(tmp_path, monkeypatch):
    plan = _plan("pendulum")
    write_json(tmp_path / "plan.json", plan)
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    attempted = []

    def callback(root, cfg, task):
        attempted.append(task["id"])
        if attempted == ["data"]:
            raise TimeoutError
        write_json(root / task["id"] / "test.json", task)

    def synthetic(root, cfg, task, parents):
        state.execute(root, cfg, task, parents, callback)

    monkeypatch.setattr(worker, "_one", synthetic)

    def test_bundle(stage):
        obj = plan["stages"][stage]
        selection = {
            "packs": [[obj["tasks"][0]["id"]]],
            "run_id": plan["run_id"],
            "stage": obj["name"],
        }
        write_json(tmp_path / "test-job.json", selection)
        worker.bundle(tmp_path, tmp_path / "test-job.json", digest(selection), 0)

    with pytest.raises(TimeoutError):
        test_bundle(0)
    with pytest.raises(ValueError, match="Missing completed input"):
        test_bundle(1)
    assert not state.verify(tmp_path, plan)
    test_bundle(0)
    test_bundle(0)
    test_bundle(1)
    assert attempted == ["data", "data", "bank"]
    complete = state.verify(tmp_path, plan)
    assert complete.keys() == {"data", "bank"}
    assert design.batches(plan["stages"][0], plan["slurm"], complete) == []
    (tmp_path / "data/test.json").write_text("different")
    with pytest.raises(ValueError, match="artifacts"):
        state.verify(tmp_path, plan, keys=["bank"])


def test_plan_collision_and_integrity(tmp_path):
    plan = _plan("pushing")
    plan["config"]["profile"] = "full"
    write_json(tmp_path / "plan.json", plan)
    with pytest.raises(ValueError, match="plan"):
        state.load(tmp_path)
    for value in ("../outside", "/tmp/escape", "..", "a/../b", "./foo", "logs"):
        with pytest.raises(ValueError, match="path"):
            design.validate([{"name": "a", "after": [], "tasks": [{"id": value, "stage": "a"}]}])
    with pytest.raises(ValueError, match="overlap"):
        design.validate(
            [
                {
                    "name": "a",
                    "after": [],
                    "tasks": [{"id": "a", "stage": "a"}, {"id": "a/b", "stage": "a"}],
                }
            ]
        )


def _synthetic_child(path):
    import os

    path.write_text(str(os.getpid()))


def test_separate_processes(tmp_path):
    worker.parallel(_synthetic_child, [(str(i), (tmp_path / str(i),)) for i in range(3)])
    assert len({(tmp_path / str(i)).read_text() for i in range(3)}) == 3
