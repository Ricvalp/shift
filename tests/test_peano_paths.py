"""Plan, selection, scoring and tracker invariants using invented fixtures only."""

from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from experiments.peano import design, pendulum, pushing, pushing_bounds, pushing_jobs, pushing_paths
from experiments.peano.__main__ import parser
from rechunk.io import write_csv
from rechunk.recovery import pushing_passage, students
from rechunk.recovery import pushing_paths as expert


def config(*args):
    return design.configuration(parser().parse_args(["plan", *args]))


@pytest.mark.parametrize("h,lengths", [(16, [8, 12, 16]), (32, [16, 24, 32])])
@pytest.mark.parametrize("name", pushing_paths.NAMES)
def test_maneuver_design(name, h, lengths):
    assert set(pushing_paths.NAMES) == set(expert.NAMES)
    c = config("pushing", "--maneuver", name, "--prediction", str(h), "--profile", "full")
    assert c["horizons"] == lengths
    cfg = pushing.settings(c)
    assert (cfg["H"], cfg["K"], cfg["bounded_max_steps"], cfg["solver"]["max_steps"]) == (
        h,
        4,
        512,
        128,
    )
    assert cfg["draws"] * len(cfg["train_times"]) * 2 == 192
    assert (cfg["base_steps"], cfg["post_steps"], cfg["policy_batch"]) == (5000, 2500, 128)
    assert max(cfg["train_times"]) + 4 + h <= cfg["steps"]
    assert cfg["kinds"] == []
    graph = design.graph(c)
    design.validate(graph)
    assert [len(stage["tasks"]) for stage in graph] == [1, 5, 960, 190, 1]
    assert [stage["gpu"] for stage in graph] == [False, True, False, True, False]
    _, inputs, teachers, policies, _ = [s["tasks"] for s in graph]
    assert all(t["depends"] == ["reference"] for t in inputs)
    sources = {t["id"]: t for t in teachers}
    for fit in c["seeds"]:
        selected = [s for s in policies if s["seed"] == fit]
        base = pushing.base_id(fit)
        controls = [x for x in selected if not x["B"]]
        assert [x["policy"] for x in controls] == ["Base", "Continued BC"]
        assert all(x["depends"] == [base] for x in controls)
        for b, r in product(lengths, (50, 80)):
            arms = [s for s in selected if s["B"] == b and s["pulse_mm"] == r]
            assert {s["policy"] for s in arms} == {
                "PATCH",
                "Constrained PATCH",
                "CCIL-MS",
                "Direct",
                "Shared constrained PATCH",
                "CCIL-MS with constrained PATCH",
            }
            for a in arms:
                assert a["depends"][0] == base
                deps = [sources[i] for i in a["depends"][1:]]
                assert all((d["B"], d["pulse_mm"], d["seed"]) == (b, r, fit) for d in deps)
                expected = (
                    ("constrained", "shooting")
                    if a["policy"] in pushing_bounds.MATCHED["constrained"]
                    else (a["method"],)
                )
                assert [(d["method"], d["shard"]) for d in deps] == list(
                    product(expected, range(8))
                )


@pytest.mark.parametrize(
    "flags",
    [
        ["pushing", "--prediction", "32"],
        ["pushing", "--maneuver", "switch"],
        ["pushing", "--horizons", "32"],
        ["pendulum", "--wandb-per-dataset"],
        *[
            [task, "--prediction", "32", "--maneuver", "switch", *extra]
            for task, extra in [
                ("k8", []),
                ("pendulum", []),
                ("pushing", ["--constrained"]),
                ("pushing", ["--intermediate"]),
                ("pushing", ["--horizons", "8"]),
                ("pushing", ["--geometries", "pose"]),
                ("pushing", ["--kinds", "standard"]),
                ("pushing", ["--wandb-per-dataset", "--wandb", "online"]),
                ("pushing", ["--retry-from", "invalid"]),
                ("pushing", ["--refit-from", "invalid"]),
            ]
        ],
    ],
)
def test_bad_flags(flags):
    with pytest.raises(ValueError):
        design.graph(config(*flags))


def test_direct_selection_and_active_block_only():
    task = dict(method="direct", policy="Direct")
    assert pushing_bounds.select_ids(task, {"direct": {8, 5}}) == [5, 8]
    assert "Direct" not in pushing_bounds.POOLS
    shared = dict(accepted=True, reason="ok", proposal_digest="fake")
    commands = np.zeros((32, 2))
    commands[16:] = 0.25
    label = dict(
        **shared,
        method="constrained",
        actions=commands,
        diagnostics=dict(active_bounds=0, active_tol=1e-8),
    )
    row = dict(**shared, active_bounds="0", bounded_attempted="False")
    pushing_jobs._check_decision(label, row, "example", 16)
    commands[15] = -0.25
    with pytest.raises(ValueError, match="active velocity"):
        pushing_jobs._check_decision(label, row, "example", 16)


def test_playback_and_evaluation_use_task_duration(tmp_path, monkeypatch):
    x = np.zeros((1, 145, 8))
    data = dict(x=x, goal=np.zeros(3))

    def fake(net, cfg, initial, steps, key):
        return initial, x[:, : steps + 1], np.zeros((1, steps, 2))

    deploy = Mock(side_effect=fake)
    monkeypatch.setattr(students, "deploy", deploy)
    logger = Mock()
    cfg = dict(gate={"id": 1})
    students.preview(cfg, data, None, 1, logger)
    assert deploy.call_args.args[3] == 144
    assert logger.movie.call_args.kwargs["gate"] == cfg["gate"]
    groups = [("nominal", 20, [dict(type="nominal", state=np.zeros(8))])]
    students.evaluate(cfg, data, None, 1, "fake", groups, tmp_path)
    assert deploy.call_args.args[3] == 124


def test_inherited_collision_cannot_be_erased(tmp_path, monkeypatch):
    # All four trials hit the target. Each fails a different check except the last.
    group = [
        dict(type="controlled", prefix_collision=g <= 0, prefix_clearance_m=g)
        for g in [-0.1, 0.1, 0.1, 0.1]
    ]
    groups = [("contact", 4, group)]
    x = np.zeros((4, 2, 8))
    x[:, -1, 2] = [0.1, 0.1, 0.095, 0.1]
    np.savez(tmp_path / "eval-0.npz", x=x, u=np.zeros((4, 1, 2)), goal=[0.1, 0.0, 0.0])
    monkeypatch.setattr(pushing_passage, "score", lambda *a: dict(clearance_m=[0.1, 0.0, 0.1, 0.1]))
    gate = dict(right=0.099)
    rows = list(pushing_paths.passage_rows(tmp_path, groups, gate))
    assert [r["safe_final_success"] for r in rows] == [False, False, False, True]
    saved = [dict(r, group=0, row=i, type="controlled") for i, r in enumerate(rows)]
    write_csv(tmp_path / "evaluation.csv", saved)
    scores = pushing_paths.passage_scores(tmp_path, groups, gate)
    assert scores["contact"]["collision"].tolist() == [True, True, False, False]
    saved[0]["safe_final_success"] = True
    write_csv(tmp_path / "evaluation.csv", saved)
    with pytest.raises(ValueError, match="safe_final_success"):
        pushing_paths.passage_scores(tmp_path, groups, gate)


def test_single_wandb_session_preserves_all_fits_and_separates_histories(tmp_path, monkeypatch):
    c = config(
        "pendulum",
        "--profile",
        "full",
        "--wandb",
        "online",
        "--data-seed",
        "3322",
        "--wandb-per-dataset",
    )
    assert c["wandb_per_dataset"]
    assert design.graph(c) == design.graph(
        config("pendulum", "--profile", "full", "--data-seed", "3322")
    )
    groups = [
        {"name": "base", "tasks": [dict(id=f"base-{h}", H=h, seed=12) for h in (1, 64)]},
        {
            "name": "students",
            "tasks": [dict(id="student", H=64, seed=12, arm="shooting", pool="natural")],
        },
    ]
    monkeypatch.setattr(pendulum, "stages", lambda *a, **kw: groups)
    for stage in groups:
        for t in stage["tasks"]:
            folder = tmp_path / t["id"]
            folder.mkdir()
            (folder / "metrics.jsonl").write_text(
                '{"train/update":8,"train/loss":1.2}\n{"fit/examples":80}\n'
            )
    tables = {}
    pendulum._upload_fits(
        SimpleNamespace(log=tables.update), SimpleNamespace(Table=lambda **k: k), tmp_path, c
    )
    assert len(tables["fits/training-h64"]["data"]) == 2
    assert len(tables["fits/training-h1"]["data"]) == 1
    assert len(tables["fits/evaluation"]["data"]) == 3


def _invented_run(root, h, dx=0, fallback=False):
    from experiments.peano import state
    from rechunk.io import digest, write_json

    name = "original" if h == 16 else "passage"
    cfg = config(
        "pushing",
        "--maneuver",
        name,
        "--prediction",
        str(h),
        "--horizons",
        "16",
        "--shards",
        "1",
        "--seeds",
        "12",
        "13",
    )
    plan = dict(schema=design.SCHEMA, stages=design.graph(cfg), config=cfg, software={"fixture": 1})
    plan["run_id"] = digest(plan)
    write_json(root / "plan.json", plan)
    hashes = {}
    rates = []
    for stage in plan["stages"]:
        for job in stage["tasks"]:
            tid = job["id"]
            folder = root / tid
            folder.mkdir(parents=True)
            if job["stage"] == "reference":
                np.savez(
                    folder / "data.npz",
                    x=np.zeros((1, 2, 8)),
                    u=np.zeros((1, 1, 2)),
                    goal=np.zeros(3),
                )
            if job["stage"] == "inputs":
                rows = [
                    dict(type="controlled", dx=dx, dy=0, draw=i, prefix=[0], state=[0])
                    for i in range(4)
                ]
                rows.append(dict(type="natural", prefix=[h]))
                write_json(folder / "handoffs.json", [["contact", 8, rows]])
            if job["stage"] == "student":
                rates.append(
                    dict(
                        B=job["B"],
                        pulse_mm=job.get("pulse_mm"),
                        seed=job["seed"],
                        policy=job["policy"],
                        split="controlled",
                        trials=4,
                        fallback=fallback and job["policy"] == "Direct",
                        final_success=0.5 if h == 16 else 0.75,
                    )
                )
            if job["stage"] == "report":
                write_csv(folder / "seeds.csv", rates)
            record = dict(
                run_id=plan["run_id"],
                task=tid,
                files=state.files(folder),
                parents={k: hashes[k] for k in job["depends"]},
            )
            hashes[tid] = digest(record)
            write_json(state.marker(root, tid), dict(record, checksum=hashes[tid]))


def test_prediction_length_comparison_checks_starts_and_changed_rates(tmp_path):
    from experiments.peano.pushing_lengths import compare

    left, right, other = (tmp_path / d for d in ("h16", "h32", "other"))
    _invented_run(left, 16)
    _invented_run(right, 32, fallback=True)
    text = compare(left, right)
    assert "| 50 | PATCH | 50.00 | 75.00 | +25.00 |" in text
    assert "| 80 | Direct | — | — | BC fallback |" in text
    _invented_run(other, 32, dx=0.1)
    with pytest.raises(ValueError, match="controlled starts"):
        compare(left, other)
    (right / "report/seeds.csv").write_text("bad")
    with pytest.raises(ValueError, match="Modified inputs"):
        compare(left, right)


def test_reference_and_clean_control_share_inputs(tmp_path, monkeypatch):
    """Cover worker dispatch through a fake expert, FM, gallery and logger."""
    from contextlib import nullcontext

    from experiments.peano import state, worker
    from rechunk.io import read_json
    from rechunk.recovery import gallery, telemetry

    c = config("pushing", "--maneuver", "passage", "--prediction", "32")
    c.update(run_id="abc", device="cpu")
    ref, base, _, policies, _ = design.graph(c)
    data = dict(x=np.zeros((1, 97, 8)), u=np.zeros((1, 96, 2)), goal=np.zeros(3))
    gate = dict(margin_m=0.004, left=0.5, right=1)
    logger = Mock()
    monkeypatch.setattr(telemetry, "session", lambda *a, **kw: nullcontext(logger))
    monkeypatch.setattr(worker, "_configure", lambda *a: None)
    monkeypatch.setattr(state, "execute", lambda root, c, t, p, fn: fn(root, c, t))
    monkeypatch.setattr(expert, "data", lambda *a: data)
    monkeypatch.setattr(expert, "audit", lambda *a: dict(mock=1))
    monkeypatch.setattr(pushing_passage, "design", lambda *a: gate)
    monkeypatch.setattr(
        pushing_passage, "score", lambda *a: dict(crossed=True, clearance_m=0.004, collision=False)
    )
    monkeypatch.setattr(gallery, "write_gallery", lambda *a: None)
    (tmp_path / "reference").mkdir()
    worker._one(tmp_path, c, ref["tasks"][0], {})
    assert logger.movie.call_args.kwargs["gate"] == gate
    assert read_json(tmp_path / "reference/audit.json")["crossed"]
    mock_train = Mock(return_value="net")
    monkeypatch.setattr(students, "train", mock_train)
    monkeypatch.setattr(students, "preview", Mock())
    monkeypatch.setattr(students, "sample", lambda net, x, cfg, rng: np.zeros((len(x), 32, 2)))
    monkeypatch.setattr(students, "handoffs", lambda *a: [])
    monkeypatch.setattr(pushing_jobs, "check_groups", lambda *a: None)
    fit = base["tasks"][0]
    folder = tmp_path / fit["id"]
    folder.mkdir(parents=True)
    worker._one(tmp_path, c, fit, {})
    assert mock_train.call_args.args[1][1].shape == (65, 32, 2)
    assert (folder / "proposals-r050.json").exists()
    assert (folder / "proposals-r080.json").exists()
    assert not (folder / "proposals-r025.json").exists()
    assert read_json(folder / "condition.json")["cfg"]["gate"] == gate
    for task in policies["tasks"][:2]:
        cfg = pushing.settings(c)
        assert len(pushing_jobs._load_base(tmp_path, task["seed"], cfg)[2]) == 24
