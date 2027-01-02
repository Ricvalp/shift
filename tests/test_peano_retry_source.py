"""Invented journals and completion receipts. No scientific imports or scheduler calls."""

import json

import pytest

from experiments.peano import pushing, state
from experiments.peano import pushing_retry_source as source
from rechunk.io import digest, encode, read_json, write_json


def _failure(cap=128):
    return {
        "accepted": False,
        "reason": "integration",
        "diagnostics": {
            "smooth_reason": "bounds",
            "bounded_attempted": True,
            "bounded_failure": "integration",
            "attempts": [
                {"stage": "smooth", "reason": "bounds"},
                {
                    "stage": "bounded",
                    "reason": "integration",
                    "detail": {"detail": "accepted step limit", "s": 0.41},
                    "accepted_steps": cap,
                },
            ],
        },
    }


def _label(i):
    label = {
        "method": "constrained",
        "geometry": "standard",
        "id": i,
        "time": 12 if i < 4 else 26,
        "condition": "assisted" if i % 2 else "natural",
        "accepted": True,
        "reason": "ok",
        "cost": {"model_calls": i, "derivative_calls": 1, "solver_seconds": 0.5},
    }
    if i == 0:
        label.update(accepted=False, reason="no_drift")
    if i in (1, 3, 5):
        label.update(_failure())
        if i == 5:
            label["diagnostics"]["attempts"][-1]["detail"]["detail"] = "minimum step"
    return label


def _record(i):
    label = _label(i)
    return {"id": f"constrained-{i}", "hash": digest(label), "value": label}


@pytest.fixture
def parent(tmp_path, monkeypatch):
    monkeypatch.setitem(source.PUSHING, "train_times", [12, 26])
    monkeypatch.setitem(source.PUSHING, "draws", 2)
    cfg = {
        "study": "pushing",
        "profile": "full",
        "seeds": [17],
        "shards": 2,
        "kinds": ["exact"],
        "horizons": [16],
        "geometries": ["standard"],
        "pulses_mm": [25, 50, 80],
    }
    plan = {"schema": 1, "config": cfg, "stages": pushing.graph(cfg)}
    plan["run_id"] = digest(plan)
    write_json(tmp_path / "plan.json", plan)
    for stage in plan["stages"]:
        for task in stage["tasks"]:
            folder = tmp_path / task["id"]
            if task["stage"] != "teacher" or task["method"] != "constrained":
                write_json(folder / "mock.json", task)
                continue
            settings = {
                "K": 4,
                "B": 16,
                "H": 16,
                "geometry": "standard",
                "pulse_mm": task["pulse_mm"],
                "solver": {"max_steps": 128},
            }
            write_json(folder / "condition.json", {"cfg": settings, "job": task})
            ids = [i for i in range(8) if i // 2 % 2 == task["shard"]]
            (folder / "candidates.jsonl").write_text(
                "".join(encode(_record(i)) + "\n" for i in ids)
            )
    _seal(tmp_path)
    return tmp_path


def _seal(root):
    """Make receipts for the invented parent without executing any worker."""
    plan = read_json(root / "plan.json")
    checksums = {}
    for key, parents in state.dependencies(plan).items():
        row = {
            "run_id": plan["run_id"],
            "task": key,
            "parents": {k: checksums[k] for k in parents},
            "files": state.files(root / key),
        }
        checksums[key] = digest(row)
        write_json(state.marker(root, key), dict(row, checksum=checksums[key]))


def _journal(root):
    return (
        root
        / pushing._teacher_id(17, "exact", 16, "standard", "constrained", 0, 25)
        / "candidates.jsonl"
    )


def test_scan_selects_only_bounded_step_limit_in_stable_order(parent):
    before = state.files(parent)
    plan, cases, baseline = source.scan(parent)
    assert (plan, cases, baseline) == source.scan(parent, verify_files=True)
    assert state.files(parent) == before
    assert [(c["seed"], c["pulse_mm"], c["id"]) for c in cases] == [
        (17, r, i) for r in (25, 50, 80) for i in (1, 3)
    ]
    for c in cases:
        assert c["teacher"].endswith(f"constrained/00{c['id'] // 2}")
        assert c["label_hash"] == digest(_label(c["id"]))
        assert c["time"] == 12
    assert baseline == [
        {
            "seed": 17,
            "pulse_mm": r,
            "attempted": 8,
            "accepted": 4,
            "model_calls": 28,
            "derivative_calls": 8,
            "seconds": 4.0,
        }
        for r in (25, 50, 80)
    ]


def test_planning_checks_receipts_and_journals_but_defers_large_files(parent):
    (parent / "report/mock.json").write_text("changed")
    source.scan(parent)
    with pytest.raises(ValueError, match="Changed or missing artifacts"):
        source.scan(parent, verify_files=True)
    with _journal(parent).open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="journal"):
        source.scan(parent)


def test_source_needs_a_complete_receipt_graph(parent):
    state.marker(parent, "report").unlink()
    with pytest.raises(ValueError, match="Missing completed input"):
        source.scan(parent)


@pytest.mark.parametrize("error", ["order", "torn", "missing", "hash", "time", "cost", "condition"])
def test_source_rejects_malformed_decisions_even_with_matching_file_hash(parent, error):
    path = _journal(parent)
    records = list(map(json.loads, path.read_text().splitlines()))
    if error == "order":
        records.reverse()
    elif error == "missing":
        records.pop()
    elif error == "hash":
        records[0]["hash"] = "invalid"
    elif error != "torn":
        label = records[0]["value"]
        if error == "time":
            label["time"] = 26
        elif error == "cost":
            label["cost"]["solver_seconds"] = -0.5
        elif error == "condition":
            label["condition"] = "assisted"
        records[0]["hash"] = digest(label)
    path.write_text("\n".join(map(encode, records)) + ("" if error == "torn" else "\n"))
    _seal(parent)
    with pytest.raises(ValueError):
        source.scan(parent)


def test_source_rejects_other_cap_or_profile(parent):
    p = _journal(parent).parent / "condition.json"
    condition = read_json(p)
    condition["cfg"]["solver"]["max_steps"] = 512
    write_json(p, condition)
    _seal(parent)
    with pytest.raises(ValueError, match="configuration"):
        source.scan(parent, verify_files=True)
    plan = read_json(parent / "plan.json")
    plan.pop("run_id")
    plan["config"]["profile"] = "pilot"
    write_json(parent / "plan.json", dict(plan, run_id=digest(plan)))
    with pytest.raises(ValueError, match="full"):
        source.scan(parent)


def test_step_limit_predicate_does_not_promote_unrelated_failures():
    label = dict(_failure(512), id=1)
    diag = label["diagnostics"]
    diag["bounded_max_steps"] = 512
    assert source.step_limit(label, 512)
    with pytest.raises(ValueError, match="Inconsistent"):
        source.step_limit(label, 128)
    diag["bounded_attempted"] = False
    assert not source.step_limit(label, 512)
    assert not source.step_limit({"accepted": False, "reason": "rank_change"}, 128)
    assert not source.step_limit(_label(5), 128)


def _build(parent, *flags):
    from experiments.peano import design
    from experiments.peano.__main__ import parser

    args = parser().parse_args(
        ["plan", "pushing", "--profile", "full", "--retry-from", str(parent), *flags]
    )
    return design.build(args)


def test_retry_cli_pins_source_and_prevents_overwrites(parent, tmp_path):
    from experiments.peano import design, pushing_retry
    from experiments.peano.__main__ import parser

    before = state.files(parent)
    plan = _build(parent, "--cpu-workers", "3", "--max-parallel", "4", "--wandb", "online")
    assert state.files(parent) == before
    assert plan["config"]["parent_run_id"] == read_json(parent / "plan.json")["run_id"]
    assert plan["config"]["caps"] == [128, 512, 2048]
    assert [len(design.batches(s, plan["slurm"])) for s in plan["stages"]] == [1, 2, 2, 1]
    assert not any(s["gpu"] for s in plan["stages"])
    _, low, high, report = plan["stages"]
    for a, b in zip(low["tasks"], high["tasks"], strict=True):
        assert a["case"] == b["case"]
        assert a["depends"] == ["prepare"]
        assert b["depends"] == ["prepare", a["id"]]
        assert {a["id"], b["id"]} <= set(report["tasks"][0]["depends"])
    with pytest.raises(ValueError, match="source run"):
        pushing_retry.graph(dict(plan["config"], parent_receipt="changed"))
    for flag in (["--intermediate"], ["--seeds", "17"], ["--horizons", "16"], ["--shards", "2"]):
        with pytest.raises(ValueError, match="inherit"):
            _build(parent, *flag)
    for conflict in (parent, parent / "report" / "new", parent.parent):
        args = parser().parse_args(
            [
                "submit",
                "pushing",
                "--profile",
                "full",
                "--retry-from",
                str(parent),
                "--out",
                str(conflict),
            ]
        )
        with pytest.raises(ValueError, match="separate"):
            design.build(args)
    with pytest.raises(ValueError, match="full"):
        design.build(parser().parse_args(["plan", "pushing", "--retry-from", str(parent)]))


def test_47_retry_cases_use_four_cpu_bundles_per_cap():
    from experiments.peano import design, pushing_retry

    stages = pushing_retry._stages([dict(seed=17, pulse_mm=80, id=i) for i in range(47)])
    design.validate(stages)
    assert [len(design.batches(s, {"cpu_workers": 12})) for s in stages] == [1, 4, 4, 1]


def _archive(parent):
    """Populate only reference arrays and saved proposals for the invented parent."""
    import numpy as np

    from experiments.peano import pushing_bounds

    cfg = pushing.settings(read_json(parent / "plan.json")["config"])
    base = parent / pushing.base_id(17)
    np.savez(base / "data.npz", x=np.zeros((1, 97, 8)), u=np.zeros((1, 96, 2)), goal=np.zeros(3))
    for radius in pushing_bounds.PULSES:
        bank = []
        for i in range(8):
            u = np.zeros((4, 2))
            if i % 2:
                u[:, 1] = radius / 2000
            bank.append(
                dict(
                    id=i,
                    time=12 if i < 4 else 26,
                    draw=i // 2 % 2,
                    condition="assisted" if i % 2 else "natural",
                    requested=u,
                    prefix=u,
                )
            )
        write_json(base / pushing_bounds.bank_name(radius), bank)
        for shard in range(2):
            folder = parent / pushing._teacher_id(
                17, "exact", 16, "standard", "constrained", shard, radius
            )
            settings = read_json(folder / "condition.json")
            settings["cfg"] = dict(
                cfg, geometry="standard", pulse_mm=radius, train_pulse=radius / 1000
            )
            write_json(folder / "condition.json", settings)
            journal = folder / "candidates.jsonl"
            lines = []
            for row in map(json.loads, journal.read_text().splitlines()):
                label = row["value"]
                label.update(
                    proposal_digest=digest((radius, bank[label["id"]])),
                    anchor=[0] * 8,
                    query=[0] * 8,
                )
                lines.append(encode(dict(row, hash=digest(label))))
            journal.write_text("\n".join(lines) + "\n")
    _seal(parent)


def test_retry_snapshot_handoff_and_reduction_with_stub_decisions(parent, monkeypatch):
    """Only orchestration. Stub every solver, dynamics, movie and tracking operation."""
    import csv
    from contextlib import nullcontext
    from types import SimpleNamespace

    import numpy as np

    from experiments.peano import pushing_retry
    from rechunk.recovery import gallery, students, telemetry, transport

    _archive(parent)
    before = state.files(parent)
    plan = _build(parent)
    root = parent.with_name(parent.name + "-retry")
    write_json(root / "plan.json", plan)
    calls, movies, metrics = [], {}, {}
    logger = SimpleNamespace(
        metrics=metrics.__setitem__,
        movie=lambda name, tracks, **kwargs: movies.update({name: tuple(tracks)}),
    )
    monkeypatch.setattr(telemetry, "session", lambda *a, **kw: nullcontext(logger))
    monkeypatch.setattr(gallery, "write_gallery", lambda *a, **kw: None)
    monkeypatch.setattr(
        transport,
        "dynamics",
        lambda plant: SimpleNamespace(
            path=lambda x, u: np.zeros((len(u) + 1, 8)), scale=np.ones(8)
        ),
    )

    def fake(cfg, data, model, spec, method, *, key):
        cap = cfg["bounded_max_steps"]
        radius = cfg["pulse_mm"]
        i = spec["id"]
        assert method == "constrained" and key == 17 and cfg["solver"]["max_steps"] == 128
        calls.append((radius, i, cap))
        label = dict(_label(i), query=[0] * 8, anchor=[0] * 8)
        diag = label["diagnostics"]
        diag.update(bounded_max_steps=cap, bounded_progress={"128": 0.41})
        last = diag["attempts"][-1]
        if cap == 2048:
            diag["bounded_progress"]["512"] = 0.7
        if i == 1 or (cap == 2048 and radius == 50):
            label.update(accepted=True, reason="ok", endpoint_error=0, actions=np.zeros((16, 2)))
            last.update(reason="ok", accepted_steps=cap // 2, detail=None)
        elif radius == 25:
            last.update(reason="qp_failed", accepted_steps=199, detail=None)
            label["reason"] = "qp_failed"
        else:
            last.update(
                accepted_steps=cap,
                detail={"detail": "accepted step limit", "s": 0.7 if cap == 512 else 0.9},
            )
        return label

    monkeypatch.setattr(students, "make_label", fake)
    config = dict(plan["config"], run_id=plan["run_id"])
    for stage in plan["stages"]:
        for task in stage["tasks"]:
            (root / task["id"]).mkdir(parents=True)
            pushing_retry.run(root, config, task)
    assert len(calls) == 8
    assert [c for c in calls if c[2] == 2048] == [(50, 3, 2048), (80, 3, 2048)]
    assert len(movies) == 3 and all(len(v) == 3 for v in movies.values())
    assert len(metrics) == 9
    with (root / "report/summary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["cap"] == "2048"]
    assert [r["accepted"] for r in rows] == ["5", "6", "5"]
    assert [r["step_limit"] for r in rows] == ["0", "0", "1"]
    assert state.files(parent) == before
    bad = root / "cap2048/s17/r080/p003/decision.json"
    rec = read_json(bad)
    rec["label"]["diagnostics"]["bounded_progress"]["512"] = 0.45
    write_json(bad, rec)
    with pytest.raises(ValueError, match="reproduce step 512"):
        pushing_retry.run(root, config, plan["stages"][-1]["tasks"][0])


def test_multi_seed_report_name_and_budget_metrics(tmp_path, monkeypatch):
    """The aggregate report belongs to every fit and uses a distinct W&B name."""
    import sys
    from types import SimpleNamespace

    from rechunk.recovery import telemetry

    monkeypatch.chdir(tmp_path)
    logged = []
    args = {}

    def init(**kwargs):
        args.update(kwargs)
        return SimpleNamespace(id="fake", log=logged.append, finish=lambda exit_code: None)

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Settings=lambda **k: k))
    out = tmp_path / "report"
    out.mkdir()
    info = dict(
        cells={"report": {"kind": "report"}},
        profile="full",
        cfg={"restarts": 8},
        seeds=[3, 5],
        run_name="constrained-patch-budget-abc",
    )
    with telemetry.session("offline", "pushing", out, "group", "report", info) as logger:
        logger.metrics("budget/r025/cap512", {"new_recoveries": 1})
    assert args["name"] == info["run_name"] and args["config"]["seeds"] == [3, 5]
    assert logged == [{"budget/r025/cap512/new_recoveries": 1}]
    assert read_json(out / "tracking.json")["logged"]
