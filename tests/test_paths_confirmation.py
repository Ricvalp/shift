"""Plan, dispatch and report wiring with invented receipts and events. No dynamics or fits."""

import csv
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from test_paths_selection import invented

from experiments.peano import (
    design,
    paths_lock,
    paths_selection,
    pushing,
    pushing_jobs,
    pushing_paths,
    slurm,
    state,
)
from experiments.peano import paths_confirmation as confirm
from experiments.peano import paths_confirmation_report as report
from experiments.peano.__main__ import parser
from rechunk.io import read_json, write_json


def _args(lock, *more):
    return parser().parse_args(
        ["plan", "pushing", "--profile", "full", "--paths-lock", str(lock), *more]
    )


@pytest.fixture(scope="module")
def locked(tmp_path_factory):
    root = tmp_path_factory.mktemp("invented")
    for name in paths_selection.NAMES:
        h = 16 if name == "original" else 32
        invented(root / f"paths-full-{name}-h{h}", name)
    lock = root / "lock.json"
    paths_lock.save(lock, paths_lock.freeze(root))
    return lock, design.build(_args(lock))


def test_lock_and_serialization(locked, tmp_path, capsys):
    lock, plan = locked
    record = read_json(lock)
    assert record["protocol"]["seeds"] == list(range(4321, 4326))
    with pytest.raises(FileExistsError):
        paths_lock.save(lock, record)
    write_json(tmp_path / "plan.json", plan)
    copy = state.load(tmp_path)
    assert copy["stages"] == design.graph(copy["config"])
    slurm.describe(copy)
    assert record["checksum"] in capsys.readouterr().out
    for tamper in ("score", "protocol", "winner", "drop"):
        broken = deepcopy(record)
        study = broken["selections"]["original"]
        if tamper == "score":
            study["scores"][0]["successes"] += 1
        if tamper == "protocol":
            broken["protocol"]["offsets_y"][0] = 0
        if tamper == "winner":
            study["winners"]["lift"]["B"] = 16
        if tamper == "drop":
            del broken["selections"]["switch"]
        bad = tmp_path / "bad.json"
        write_json(bad, broken)
        with pytest.raises(ValueError, match="Lock"):
            paths_lock.load(bad)


@pytest.mark.parametrize(
    "flags",
    [
        "--profile pilot",
        "--confirm",
        "--intermediate",
        "--constrained",
        "--seeds 3321",
        "--maneuver switch --prediction 32",
        "--horizons 8",
        "--kinds standard",
        "--geometries pose",
        "--shooting-horizon 16",
        "--shards 1",
        "--data-seed 123",
    ],
)
def test_no_manual_tuning(flags):
    with pytest.raises(ValueError, match="no design overrides"):
        design.configuration(_args("not-read.json", *flags.split()))


def test_graph_reuses_shared_original_and_skips_unselected_combinations(locked):
    _, plan = locked
    config = plan["config"]
    stages = {s["name"]: s["tasks"] for s in plan["stages"]}
    assert len(stages["reference"]) == 5
    assert len(stages["inputs"]) == 25
    assert len(stages["outcomes"]) == 5
    h16 = [t for t in stages["teacher"] if t["H"] == 16]
    assert len(h16) == 2 * 4 * 8 * 5
    assert {(t["B"], t["pulse_mm"]) for t in h16} == {(8, 50), (12, 80)}
    assert len([t for t in stages["student"] if t["H"] == 16]) == 5 * (2 + 2 * 11)
    assert max(len(design.batches(s, plan["slurm"])) for s in plan["stages"]) <= 1001
    deps = state.dependencies(plan)
    assert set(deps["report"]) == {t["id"] for t in stages["outcomes"]}
    for task in stages["student"]:
        expected = 1 + config["shards"] * len(pushing._required(task["method"], task["policy"]))
        assert len(deps[task["id"]]) == expected
        assert all(k.startswith(f"{task['motion']}-h{task['H']}/") for k in deps[task["id"]])
    # Original and safe passage use distinct winners here, sharing H=32 controls.
    common = set(deps["outcomes/original"]) & set(deps["outcomes/passage"])
    assert len(common) == 1 + 5 * (1 + 2)
    assert all(k.startswith("passage-h32/") for k in common)
    assert set.union(*(set(deps[t["id"]]) for t in stages["outcomes"])) == {
        t["id"] for k in ("reference", "inputs", "teacher", "student") for t in stages[k]
    }


def test_worker_dispatch_uses_local_paths_and_settings(locked, tmp_path, monkeypatch):
    _, plan = locked
    cfg = dict(plan["config"], run_id=plan["run_id"])
    stages = {s["name"]: s["tasks"] for s in plan["stages"]}
    jobs = []

    def worker(root, config, task):
        jobs.append(task)
        if task["stage"] == "reference":
            (root / "reference").mkdir(parents=True)
            np.savez(root / "reference/data.npz", x=[1], u=[2], goal=[3])
        assert root == tmp_path / "original-h16"
        assert task["id"].split("/")[0] == task["stage"]
        assert task in next(s["tasks"] for s in pushing.graph(config) if s["name"] == task["stage"])
        settings = pushing.settings(config)
        assert settings["offsets_y"] == list(pushing.CONFIRM_Y)
        assert settings["offsets"] == list(pushing.CONFIRM_OFFSETS)
        assert settings["K"] == 4 and settings["H"] == 16
        other = pushing_paths.development_grid(settings)
        assert "offsets_y" not in other and "development_offsets" not in other
        assert (
            len(
                set(product(other["offsets"], repeat=2))
                | set(product(settings["offsets"], settings["offsets_y"]))
            )
            == 98
        )
        assert pushing.tracking_group(config) == pushing.tracking_group(cfg)

    monkeypatch.setattr(confirm, "check_grids", lambda *args: None)
    monkeypatch.setattr(pushing, "run", worker)
    monkeypatch.setattr(pushing_paths, "reference", worker)
    for stage in ("reference", "inputs", "teacher", "student"):
        confirm.run(tmp_path, cfg, next(t for t in stages[stage] if t["H"] == 16))
    assert len(jobs) == 4


def _groups(cfg):
    zero = "offsets_y" in cfg
    groups = [
        ["nominal", 0, [dict(type="nominal", phase="reset", draw=i) for i in range(cfg["repeats"])]]
    ]
    for phase, t in cfg["phases"].items():
        rows = [
            dict(
                type="controlled",
                phase=phase,
                draw=i,
                dx=x,
                dy=y,
                prefix=[[x, y]] * 4,
                state=[0] * 8,
            )
            for x, y, i in product(
                cfg["offsets"], cfg.get("offsets_y", cfg["offsets"]), range(cfg["repeats"])
            )
        ]
        if zero:
            rows.extend(
                dict(type="zero", phase=phase, draw=i, dx=0, dy=0) for i in range(cfg["repeats"])
            )
        rows.extend(dict(type="natural", phase=phase, draw=i) for i in range(cfg["repeats"]))
        groups.append([phase, t + 4, rows])
    return groups


def test_grids_check_applied_commands_and_paired_states(locked, tmp_path):
    _, plan = locked
    cfg = pushing.settings(confirm.inner(plan["config"], "passage", 32))
    (tmp_path / "reference").mkdir()
    np.savez(tmp_path / "reference/data.npz", u=np.zeros((1, 96, 2)))
    old = _groups(pushing_paths.development_grid(cfg))
    new = _groups(cfg)
    base = tmp_path / pushing.base_id(1)
    write_json(base / "handoffs.json", new)
    write_json(base / "handoffs-development.json", old)
    starts = {}
    source = {"controlled": paths_selection.controlled(old)}
    grids = confirm.check_grids(tmp_path, 1, cfg, source, starts)
    assert len(grids[""][0][1][2]) == 408 and len(grids["development"][0][1][2]) == 400
    new[1][2][0]["state"] = [2]
    write_json(base / "handoffs.json", new)
    with pytest.raises(ValueError, match="Different confirmation"):
        confirm.check_grids(tmp_path, 1, cfg, source, starts)
    with pytest.raises(ValueError, match="controlled states"):
        confirm.check_grids(tmp_path, 1, cfg, source, {})
    new[1][2][0]["state"] = [0] * 8
    for r in new[1][2][:8]:
        r["prefix"] = old[1][2][0]["prefix"]
    write_json(base / "handoffs.json", new)
    with pytest.raises(ValueError, match="Applied prefix"):
        confirm.check_grids(tmp_path, 1, cfg, source, {})


def test_same_policy_evaluated_twice_without_refitting(locked, tmp_path, monkeypatch):
    _, plan = locked
    config = confirm.inner(dict(plan["config"], device="cpu"), "switch", 32)
    cfg = pushing.settings(config)
    base = tmp_path / "base"
    write_json(base / "handoffs.json", _groups(cfg))
    write_json(base / "handoffs-development.json", _groups(pushing_paths.development_grid(cfg)))
    net = object()
    seen = []
    monkeypatch.setattr(
        pushing_jobs, "_load_base", lambda *a: (base, {"x": np.zeros((1, 1)), "goal": None}, [])
    )
    monkeypatch.setattr(
        pushing_jobs.students, "load", lambda *a: ({"step": cfg["base_steps"]}, net)
    )

    def evaluate(cfg, data, network, key, policy, groups, out):
        seen.append((network, key, out))
        rows = [
            dict(type=kind, success=True, final_success=False, min_goal_error=0, dx=0, dy=0)
            for kind in ("controlled", "natural", "nominal")
        ]
        return rows, {"contact": (0, [])}

    monkeypatch.setattr(pushing_jobs.students, "evaluate", evaluate)
    task = dict(stage="student", method="base", policy="Base", seed=4321)
    logger = SimpleNamespace(movie=lambda *a, **kw: None, metrics=lambda *a: None)
    pushing_jobs.student(tmp_path, config, task, cfg, tmp_path, logger)
    assert seen == [(net, 4321, tmp_path), (net, 4321, tmp_path / "development")]
    assert all((p / "evaluation.csv").exists() for _, _, p in seen)


def test_report_across_all_outcomes_with_invented_scores(locked, tmp_path, monkeypatch):
    _, plan = locked
    cfg = dict(plan["config"], run_id=plan["run_id"])
    stages = {s["name"]: s["tasks"] for s in plan["stages"]}
    for task in stages["reference"]:
        path = tmp_path / task["id"]
        path.mkdir(parents=True)
        np.savez(path / "data.npz", x=[1], u=[2], goal=[3])
        write_json(path / "gate.json", {})

    # Short synthetic trial lists. Do not generate any motion, call a solver or render.
    def grids(*args):
        return {"": ([], {}), "development": ([], {})}

    def policies(path, settings, local, stages, seed, gate, audit, grids, pairs):
        for task in stages["student"]:
            if task["seed"] != seed or (task["B"] and (task["B"], task["pulse_mm"]) not in pairs):
                continue
            for subdir in grids:
                n = 1 + (seed - 4321) if task["method"] == "constrained" else 1
                hits = np.arange(6) < n
                scores = {"controlled": dict(success=hits, final_success=hits)}
                if gate is not None:
                    scores["controlled"].update(
                        safe_final_success=hits, collision=~hits, crossed=hits
                    )
                yield task, subdir, scores, int(bool(task["B"])), False

    monkeypatch.setattr(confirm, "check_grids", grids)
    monkeypatch.setattr(report.paths, "verified_policies", policies)
    monkeypatch.setattr(paths_selection, "TRIALS", 6)
    monkeypatch.setattr(report, "_movies", lambda *args: None)
    monkeypatch.setattr(report, "write_gallery", lambda *args: None)
    for task in [*stages["outcomes"], *stages["report"]]:
        (tmp_path / task["id"]).mkdir(parents=True)
        confirm.run(tmp_path, cfg, task)
    with (tmp_path / "report/primary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["outcome"] for r in rows] == list(paths_selection.NAMES)
    for row in rows:
        assert float(row["delta_pp"]) == pytest.approx(100 / 3)
        assert float(row["family_lo"]) < float(row["lo"]) < float(row["delta_pp"])
        assert float(row["family_hi"]) > float(row["hi"]) > float(row["delta_pp"])
    assert rows[-1]["metric"] == "safe_final_success"
    assert read_json(tmp_path / "report/lock.json") == cfg["paths_lock"]


def test_gate_and_reference_are_frozen(locked, tmp_path):
    _, plan = locked
    source = plan["config"]["paths_lock"]["selections"]["passage"]["sources"][0]
    (tmp_path / "reference").mkdir()
    np.savez(tmp_path / "reference/data.npz", x=[1], u=[2], goal=[3])
    write_json(tmp_path / "reference/gate.json", {})
    confirm.check_reference(tmp_path, source)
    write_json(tmp_path / "reference/gate.json", {"right": 1})
    with pytest.raises(ValueError, match="geometry"):
        confirm.check_reference(tmp_path, source)
    np.savez(tmp_path / "reference/data.npz", x=[1], u=[2], goal=[1])
    with pytest.raises(ValueError, match="demonstration"):
        confirm.check_reference(tmp_path, source)


def test_controls_keep_constrained_start_ids_and_use_the_correct_clean_window(
    monkeypatch, tmp_path
):
    cfg = dict(K=4, H=5)
    x = np.arange(96).reshape(12, 8)
    u = np.arange(22).reshape(11, 2)
    labels = {
        i: dict(time=t, query=x[0] + i * 100, actions=None) for i, t in [(3, 2), (1, 1), (2, 1)]
    }
    monkeypatch.setattr(pushing_jobs, "_labels", lambda *a: labels)
    for name in ("Copied commands", "Duplicate expert"):
        task = dict(policy=name, method="constrained", pulse_mm=50)
        pairs, ids = pushing_jobs._cohort(tmp_path, {}, task, cfg, {"x": [x], "u": [u]}, [])
        assert ids == [1, 2, 3]
        assert np.array_equal(pairs[1], np.stack([u[5:10], u[5:10], u[6:11]]))
        expected = x[[5, 5, 6]] if name == "Duplicate expert" else [labels[i]["query"] for i in ids]
        assert np.array_equal(pairs[0], expected)
        assert all(r["actions"] is None for r in labels.values())
        with pytest.raises(ValueError, match="Incomplete demonstration"):
            pushing_jobs.clean_targets(name, labels, cfg, x, u[:-1])


def test_wrapper_separates_preview_freeze_plan_and_submission(tmp_path, monkeypatch):
    # Capture CLI arguments without invoking any worker, W&B or scheduler.
    import os
    import subprocess

    from rechunk.io import ROOT

    stub = tmp_path / "python"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])

    def invoke(verb):
        result = subprocess.run(
            ["bash", str(ROOT / "hpc/peano/paths.sh"), verb, "confirmation"],
            cwd=tmp_path,
            check=True,
            text=True,
            capture_output=True,
        )
        return [s for s in result.stdout.splitlines() if not s.startswith("== ")]

    selector = ["-B", "-m", "experiments.peano.paths_lock"]
    assert invoke("preview") == selector
    assert invoke("lock") == selector + ["--out", "plans/paths-confirmation.json"]
    for verb in ("plan", "submit"):
        cmd = invoke(verb)
        assert cmd[:3] == ["-B", "-m", "experiments.peano"]
        args = parser().parse_args(cmd[3:])
        assert args.action == verb and args.wandb == "online" and args.profile == "full"
        assert str(args.paths_lock) == "plans/paths-confirmation.json"
        if verb == "submit":
            assert str(args.out) == "runs/peano/paths-confirmation"
    (tmp_path / "runs/peano/paths-confirmation").mkdir(parents=True)
    assert invoke("submit") == []
