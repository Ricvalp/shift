"""Pure scheduling, invented teacher records and a stubbed report integration.

No expert, solver, simulator, fit, rendering or network call is executed.
"""

import csv
import json
from collections import Counter, defaultdict

import numpy as np
import pytest

from experiments.peano import design
from experiments.peano import pendulum as study
from experiments.peano import pendulum_data as data
from experiments.peano import pendulum_report as report
from experiments.pendulum_students import evaluation, training
from rechunk.io import digest, read_json, sha256, write_json

B = study.B


def test_independent_tasks_and_data_seeds():
    graph = study.stages("full", [1, 2, 3, 4, 5], data_seed=42)
    design.validate(graph)
    stages = {s["name"]: s["tasks"] for s in graph}
    assert not any(s["gpu"] for s in graph)
    assert len(stages["base"]) == 10
    assert len(stages["teachers"]) == 200
    assert len(stages["students"]) == 240
    assert {(t["slot"], t["method"]) for t in stages["teachers"]} == {
        (i, m) for i in range(50) for m in study.TEACHERS
    }
    parents = {t["id"]: t for t in stages["base"]}
    for task in stages["students"]:
        parent = parents[task["parent"]]
        assert parent["updates"] == 800
        assert task["updates"] == (800 if task["arm"] == "base" else 400)
        assert parent["H"] == task["H"] and parent["seed"] == task["seed"]
        assert (task["H"], task["K"]) in {(1, 1), (64, 4)}
        assert task["parent"] in task["depends"]
    assert study.settings("full", 3321)["eval_seed"] == 73219
    assert study.settings("full", 42)["eval_seed"] != study.settings("full", 43)["eval_seed"]
    assert study.stages("full", [42]) == study.stages("full", [42], data_seed=43)
    with pytest.raises(ValueError, match="unique"):
        study.stages("full", [42, 42])


def _teacher_fixture():
    starts = [
        {
            "start": i,
            "anchor": 0,
            "episode_id": 11,
            "time": 0,
            "radius": 1,
            "direction": i,
            "redraws": 0,
            "episode": 0,
            "query": [float(i), 0.0],
        }
        for i in range(8)
    ]
    dataset = {"x": np.full((1, B + 1, 2), 91.0), "u": np.full((1, B, 1), 92.0)}
    return {"starts": starts}, dataset


def test_shooting_restart_audit_does_not_rescue_rejected_choice(monkeypatch, tmp_path):
    bank, dataset = _teacher_fixture()
    window = {
        "kind": "window",
        "anchor": 0,
        "horizon": B,
        "episode_id": 11,
        "time": 0,
        "labels": 8,
        "expert": dataset["u"][0],
        "expert_states": dataset["x"][0],
        "target": dataset["x"][0, -1],
    }
    rows = [
        dict(
            start,
            kind="proposal",
            method="shooting",
            horizon=B,
            eligible=True,
            recorded=window["target"],
            target=window["target"],
            restart=j,
            first=j == 1,
            model_valid=j > 0,
            valid=j > 1 or (j == 1 and start["start"] == 0),
        )
        for start in bank["starts"]
        for j in range(8)
    ]
    monkeypatch.setattr(data.store, "records", lambda path: [window, *reversed(rows)])
    records = list(data._records(tmp_path, "shooting", 0, bank, dataset))
    assert records[0][2]["restart"] == 1
    assert all(r[2] is None for r in records[1:])
    rows[-1]["query"] = [999, 0]
    with pytest.raises(ValueError, match="query"):
        list(data._records(tmp_path, "shooting", 0, bank, dataset))
    rows.pop()
    with pytest.raises(ValueError, match="restart"):
        list(data._records(tmp_path, "shooting", 0, bank, dataset))


def _labels(folder, cfg, *, empty=False):
    bank, dataset = _teacher_fixture()
    ids = {
        "constrained": [0, 1, 2, 3],
        "shooting": [2, 3, 4],
        "direct": [2, 3],
        "lift": [] if empty else [2],
    }
    selected = {
        arm: {
            i: (np.column_stack([np.full(B + 1, i), np.arange(B + 1)]), np.full(B, i + 10.0))
            for i in starts
        }
        for arm, starts in ids.items()
    }
    packed = data.labels._pack(B, selected, bank, dataset)
    cohorts = list(data._cohorts(cfg, packed))
    np.savez(folder / "labels-64.npz", **packed)
    write_json(folder / "pools.json", cohorts)
    return {(r["pool"], r["arm"]): r["ids"] for r in cohorts}


def test_support_control_start_alignment_and_empty_pools(tmp_path):
    cfg = study.settings("full", 42)
    cohorts = _labels(tmp_path, cfg)
    assert cohorts == _labels(tmp_path, cfg)
    for arm in study.PAIRED:
        assert cohorts["matched", arm] == [2]
        assert cohorts["pairwise", arm] == [2, 3]
        for j in range(5):
            support = cohorts[f"equal-{j}", arm]
            assert len(support) == len(set(support)) == 3
            assert set(support) <= set(cohorts["natural", arm])

    def pairs(arm, H=1, pool="natural"):
        return data.examples(tmp_path, {"arm": arm, "H": H, "pool": pool})[0]

    x, u = pairs("constrained", pool="pairwise")
    np.testing.assert_array_equal(x[:, 1], np.tile(np.arange(B), 2))
    np.testing.assert_array_equal(u[:, 0], np.repeat([12.0, 13.0], B))
    x, u = pairs("shooting", B, "pairwise")
    np.testing.assert_array_equal(x, [[2, 0], [3, 0]])
    np.testing.assert_array_equal(u[:, 0], [12, 13])
    x, u = pairs("copied")
    np.testing.assert_array_equal(x, pairs("constrained")[0])
    assert np.all(u == 92) and np.all(pairs("duplicate")[0] == 91)
    _labels(tmp_path, cfg, empty=True)
    x, u = pairs("constrained", B, "matched")
    assert x.shape == (0, 2) and u.shape == (0, B)
    rows = read_json(tmp_path / "pools.json")
    rows[0]["ids"] = [123]
    write_json(tmp_path / "pools.json", rows)
    with pytest.raises(ValueError, match="subset"):
        pairs(rows[0]["arm"])


def _original(n):
    rows = []

    def add(episode, role, time, radius):
        rows.append(
            {
                "case": len(rows),
                "role": role,
                "time": time,
                "radius": radius,
                "steps": 500 - time,
                "episode": episode,
                "dtheta": radius * 0.1,
                "domega": radius * 0.2,
                "theta": 1.0 + radius * 0.1,
                "omega": 2.0 + radius * 0.2,
                "expert_hold": True,
                "expert_occupancy": 1.0,
            }
        )

    for j in range(n):
        add(j, "clean", 0, 0.0)
        for t in study.TIMES:
            add(j, "anchor", t, 0.0)
            for r in evaluation.RADII:
                add(j, "perturbed", t, r)
    return rows


def test_original_vs_late_and_duration_populations():
    original = _original(2)
    cases = data._extend(original, 10.0)
    assert cases[: len(original)] == [dict(c, branch="original") for c in original]
    assert [r["case"] for r in cases] == list(range(48))
    report._check_cases({"cases": cases, "episodes": 2})
    groups = report.scopes(cases)
    assert len(groups["perturbed"]) == 16
    assert len(groups["late"]) == 14
    assert {r["steps"] for r in groups["late"]} == {150}
    for r in groups["late"]:
        assert r["omega"] == pytest.approx(2 + 0.2 * r["radius"])
    for t in study.TIMES:
        assert {r["steps"] for r in groups[f"duration-t{t}"]} == {300}
    with pytest.raises(ValueError):
        report._check_cases({"cases": cases[:-1], "episodes": 2})


def test_equal_repeats_are_not_extra_fits():
    vectors = {}
    for seed in [11, 12]:
        vectors[1, "control", "continued", "late", seed] = [[0, 0]]
        vectors[1, "equal", "constrained", "late", seed] = [[0, 1], [1, 1]]
        vectors[1, "equal", "shooting", "late", seed] = [[1, 0], [1, 0]]
    _, pairs = report._compare(vectors, defaultdict(bool), {"equal_repeats": 2}, [11, 12])
    (diff,) = [p for p in pairs if p["ref_arm"] == "shooting"]
    assert diff["positive_fits"] == 2 and diff["per_seed_pp"] == [25.0, 25.0]
    vectors[1, "equal", "shooting", "late", 11].pop()
    with pytest.raises(ValueError, match="replicates"):
        report._compare(vectors, defaultdict(bool), {"equal_repeats": 2}, [11, 12])


def test_late_comparisons_select_same_pool_and_detect_missing_or_duplicate_pairs():
    rows = [
        {
            "H": h,
            "arm": "constrained",
            "ref_arm": "shooting",
            "scope": "late",
            "pool": pool,
            "ref_pool": pool,
            "delta_pp": i + 1,
        }
        for h in (1, 64)
        for i, pool in enumerate(("natural", "matched", "pairwise", "equal"))
    ]
    other = [
        dict(rows[0], arm="shooting", ref_pool="pairwise", delta_pp=-1),
        dict(rows[0], arm="shooting", ref_pool="equal", delta_pp=-2),
        dict(rows[0], ref_pool="equal"),
        dict(rows[0], arm="lift"),
        dict(rows[0], ref_arm="direct"),
        dict(rows[0], scope="late-r2"),
    ]
    assert report._late_patch_vs_shooting([*other, *rows]) == rows
    for bad in (rows[1:], rows + rows[:1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError, match="late comparison"):
            report._late_patch_vs_shooting(bad)


def _fake_fit(data_path, out, *, parent, added, log, replay_log, **schedule):
    n = len(added[0]) if added else 0
    draws = schedule["updates"] * schedule["batch"]
    (out / "model.pt").write_bytes(b"fixture")
    write_json(
        out / "fit.json",
        dict(
            **schedule,
            snapshots=[],
            selection="last",
            data_sha256=sha256(data_path / "d3.npz"),
            added_sha256="rows" if added else None,
            parent_sha256=sha256(parent / "model.pt") if parent else None,
            post=bool(parent),
            n_added=n,
            fallback=added is not None and not n,
            final={
                "examples": draws,
                "updates": schedule["updates"],
                "added_examples": draws // 2 if n else 0,
            },
            draw_hashes=["same clean", "same extra"],
        ),
    )


def _fake_score(folder, dest, net, H, K):
    bank = read_json(folder / "bank.json")
    rows = [
        dict(
            case,
            H=H,
            K=K,
            hold=False,
            occupancy=0.0,
            upright_steps=0,
            queries=(case["steps"] + K - 1) // K,
            capture_s=None,
            first_upright_s=None,
            first_censored=True,
            capture_censored=True,
            clipped=0.0,
            saturation=0.0,
            peak_speed=0.0,
            duration_s=case["steps"] * 0.02,
        )
        for case in bank["cases"]
    ]
    write_json(dest / "outcomes.json", rows)
    write_json(
        dest / "evaluation.json", {"H": H, "K": K, "n": len(rows), "bank_id": bank["bank_id"]}
    )
    return rows


def test_report_with_stubbed_training_and_no_plant(monkeypatch, tmp_path):
    cfg = study.settings("pilot", 3321)
    cfg.update(run_id="offlinefixture", seeds=[1], wandb="disabled")
    monkeypatch.setattr(training, "train", _fake_fit)
    monkeypatch.setattr(training, "load", lambda *a: None)
    monkeypatch.setattr(evaluation, "evaluate", _fake_score)
    monkeypatch.setattr(report, "_visuals", lambda *a: None)
    for folder in ("data", "bank", "labels"):
        (tmp_path / folder).mkdir()
    (tmp_path / "data/d3.npz").write_bytes(b"fake")
    cases = data._extend(_original(cfg["episodes"]), 10.0)
    bank = {"cases": cases, "episodes": cfg["episodes"]}
    write_json(tmp_path / "bank/bank.json", dict(bank, bank_id=digest(bank)))
    _labels(tmp_path / "labels", cfg, empty=True)
    for stage in study.stages("pilot", [1]):
        if stage["name"] in ("base", "students", "report"):
            for task in stage["tasks"]:
                (tmp_path / task["id"]).mkdir(parents=True)
                study.run(tmp_path, cfg, task)
    summary = read_json(tmp_path / "report/summary.json")
    assert all(r["hold"] == 0 for r in summary)
    assert all(r["fallback"] for r in summary if r["pool"] == "matched")
    assert len([r for r in summary if r["scope"] == "late"]) == 28
    dest = tmp_path / "report"
    markdown = (dest / "report.md").read_text()
    assert "BC fallback" in markdown
    expected = [(h, p) for h in (1, 64) for p in ("natural", "matched", "pairwise", "equal")]
    table = markdown.split("## Paired late hold differences")[1]
    cells = [line.split("|") for line in table.splitlines() if line.startswith(("| 1 |", "| 64 |"))]
    assert Counter((int(c[1]), c[2].split()[0]) for c in cells) == Counter(expected)
    # This file receives the same scalar keys that the SDK would receive.
    keys = [
        key
        for line in (dest / "metrics.jsonl").read_text().splitlines()
        for key in json.loads(line)
        if key.endswith("/paired/delta_pp")
    ]
    assert Counter(keys) == Counter(f"late/h{h}/{p}/paired/delta_pp" for h, p in expected)
    # Within-method coverage comparisons stay in the detailed CSV.
    with (dest / "paired.csv").open() as f:
        controls = [
            (int(r["H"]), r["ref_pool"])
            for r in csv.DictReader(f)
            if r["scope"] == "late" and r["arm"] == r["ref_arm"] == "shooting"
        ]
    assert sorted(controls) == [(h, p) for h in (1, 64) for p in ("equal", "pairwise")]
