"""Plan, partition, and label accounting tests on invented arrays only."""

import json
from itertools import product

import numpy as np
import pytest

from experiments.peano import design, pushing
from experiments.peano import pushing_jobs as jobs
from rechunk.artifacts import Journal


def _config(**changes):
    return {
        "study": "pushing",
        "profile": "full",
        "seeds": [3321],
        "shards": 4,
        "horizons": [8, 16],
        "kinds": ["exact"],
        "geometries": list(pushing.GEOMETRIES),
        **changes,
    }


def _by_stage(config):
    stages = pushing.graph(config)
    design.validate(stages)
    return {s["name"]: s["tasks"] for s in stages}


def test_pushing_plan_keeps_controls_shared_and_shards_disjoint():
    cfg = _config(seeds=[1, 2])
    plan = _by_stage(cfg)
    assert [len(v) for v in plan.values()] == [2, 160, 44, 1]
    inputs, teachers, students, report = plan.values()
    assert {t["kind"] for t in inputs} == {"base"}
    single = [t for t in students if t["seed"] == 2]
    assert [t["policy"] for t in single if not t["B"]] == ["Base", "Continued BC"]
    assert sum(t["policy"] == "Shooting" for t in single) == 2
    for b in cfg["horizons"]:
        for name in ("ReCHUNK", "Direct"):
            assert {t["geometry"] for t in single if t["B"] == b and t["policy"] == name} == set(
                cfg["geometries"]
            )
        for t in [t for t in single if t["B"] == b]:
            assert t["depends"][0] == pushing.base_id(2)
            matches = [p for p in teachers if p["id"] in t["depends"]]
            assert {p["shard"] for p in matches} == set(range(4))
            assert all(
                p["B"] == b
                and p["seed"] == 2
                and p["geometry"] == t["geometry"]
                and p["method"] == t["method"]
                for p in matches
            )
    assert set(report[0]["depends"]) == {t["id"] for t in inputs + teachers + students}


def test_k8_matches_all_original_policies_and_shares_world_models():
    config = _config(study="k8", kinds=list(pushing.KINDS), horizons=[8], geometries=["standard"])
    plan = _by_stage(config)
    assert [len(v) for v in plan.values()] == [3, 48, 32, 1]
    assert pushing.settings(config)["K"] == 8
    for kind in pushing.KINDS:
        names = {t["policy"] for t in plan["student"] if t["kind"] in ("shared", kind)}
        assert names == {"Base", "Continued BC", *pushing.PRIMARY.values(), *pushing.EXTRA}
    for teacher in plan["teacher"]:
        models = [t["kind"] for t in plan["inputs"] if t["id"] in teacher["depends"]]
        assert models == (["base"] if teacher["kind"] == "exact" else ["base", teacher["kind"]])


def test_confirmation_fresh_fits_grid_and_matched_teacher_ids():
    config = _config(confirm=True, seeds=[9000], horizons=[16], geometries=["rotation"])
    plan = _by_stage(config)
    saved = pushing.settings(_config())
    locked = pushing.settings(config)
    assert set(saved["offsets"]) & set(locked["offsets"]) == {0}
    assert locked == dict(
        saved, offsets=list(pushing.CONFIRM_OFFSETS), offsets_y=list(pushing.CONFIRM_Y)
    )
    assert set(saved["offsets"]).isdisjoint(locked["offsets_y"])
    assert sum(locked["offsets_y"]) == pytest.approx(0)
    assert len(plan["student"]) == 14
    assert {t["geometry"] for t in plan["student"] if t["policy"] == "ReCHUNK"} == {
        "standard",
        "rotation",
    }
    primary = {t["policy"]: t for t in plan["student"]}
    assert len(primary) == 12
    assert primary["Matched PATCH"]["depends"] == primary["Matched shooting"]["depends"]
    parents = {
        t["method"]: t["geometry"]
        for t in plan["teacher"]
        if t["id"] in primary["Matched PATCH"]["depends"]
    }
    assert parents == {"shooting": "standard", "lift": "rotation"}


@pytest.mark.parametrize(
    "changes",
    [
        {"study": "k8"},
        {"shards": 0},
        {"shards": 13, "profile": "pilot"},
        {"kinds": []},
        {"seeds": [2, 2]},
        {"horizons": [17]},
        {"horizons": [8, 8]},
        {"geometries": ["bad"]},
        {"confirm": True},
        {"confirm": True, "horizons": [8], "geometries": ["pose"]},
    ],
)
def test_bad_plan_fails_before_submitting(changes):
    with pytest.raises(ValueError):
        pushing.graph(_config(**changes))


def _bank():
    return [
        {"id": i, "time": time, "draw": draw, "condition": condition, "prefix": np.zeros((2, 2))}
        for i, (time, draw, condition) in enumerate(
            product([0, 5], range(3), ["natural", "assisted"])
        )
    ]


def _invented(tmp_path, shards=4, b=2):
    bank = _bank()
    config = {"shards": shards}
    cfg = {
        "train_times": [0, 5],
        "draws": 3,
        "K": 2,
        "H": 4,
        "B": b,
        "solver": {"endpoint_tol": 1e-6},
    }
    data = {"x": np.zeros((1, 15, 8)), "u": np.zeros((1, 14, 2))}
    for method, ids in (
        ("lift", {1, 4, 5, 7, 10}),
        ("direct", {1, 8}),
        ("shooting", {4, 5, 6}),
        ("fixed", set()),
    ):
        g = "rotation" if method in ("direct", "lift") else "standard"
        for k in range(shards):
            name = pushing._teacher_id(42, "exact", b, g, method, k)
            journal = Journal(tmp_path / name / "candidates.jsonl")
            for row in jobs._part(bank, shards, k):
                i = row["id"]
                u = np.zeros((4, 2))
                u[:b] = 0.01 if method == "lift" else 0.02
                value = dict(
                    row,
                    geometry=g,
                    method=method,
                    accepted=i in ids,
                    query=np.full(8, i),
                    actions=u,
                    endpoint_error=0,
                )
                journal.get(f"{method}-{i}", lambda value=value: value)
    return config, cfg, data, bank


@pytest.mark.parametrize("shards", [1, 2, 4, 5, 6])
@pytest.mark.parametrize("b", [2, 4])
def test_invented_support_invariant_under_sharding(tmp_path, shards, b):
    config, cfg, data, bank = _invented(tmp_path, shards, b)
    jobs._check_bank(bank, cfg)
    expected = {
        "Base": [],
        "Continued BC": [],
        "Copied": [1, 4, 5, 7, 10],
        "Duplication": [1, 4, 5, 7, 10],
        "ReCHUNK": [1, 4, 5, 7, 10],
        "Shooting": [4, 5, 6],
        "Fixed": [],
        "Direct": [1, 8],
        "Paired lift": [1],
        "Paired direct": [1],
        "Matched PATCH": [4, 5],
        "Matched shooting": [4, 5],
    }
    methods = {v: k for k, v in pushing.PRIMARY.items()} | pushing.EXTRA
    for name, want in expected.items():
        t = pushing._student(
            42, "exact", b, "rotation", methods.get(name, name.lower()), name, shards
        )
        pairs, ids = jobs._cohort(tmp_path, config, t, cfg, data, bank)
        assert ids == want
        if not ids:
            assert pairs is None
            continue
        x, u = pairs
        assert np.all(x[:, 0] == (0 if name == "Duplication" else np.array(ids)))
        if name in ("Copied", "Duplication"):
            assert not u.any()
        else:
            assert np.all(u[:, :b] == (0.01 if methods[name] == "lift" else 0.02))
            assert not u[:, b:].any()


@pytest.mark.parametrize(
    "change", ["miss", "truncation", "duplicate", "hash", "geometry", "suffix", "mismatched"]
)
def test_corrupt_or_unpaired_inputs_are_rejected(tmp_path, change):
    config, cfg, data, bank = _invented(tmp_path)
    t = pushing._student(42, "exact", 2, "rotation", "shooting", "Matched shooting", 4)
    path = (
        tmp_path / pushing._teacher_id(42, "exact", 2, "rotation", "lift", 2) / "candidates.jsonl"
    )
    original = path.read_text()
    row = json.loads(original.splitlines()[0])
    if change == "miss":
        new = ""
    elif change == "truncation":
        new = original[:-1]
    elif change == "duplicate":
        new = original + original
    else:
        if change == "hash":
            row["hash"] = "invalid"
        if change == "geometry":
            row["value"]["geometry"] = "standard"
        if change == "suffix":
            row["value"]["actions"][-1][0] = 0.1
        if change == "mismatched":
            row["value"]["query"][0] = 99
        if change != "hash":
            row["hash"] = jobs.digest(row["value"])
        new = json.dumps(row) + "\n" + "\n".join(original.splitlines()[1:]) + "\n"
    path.write_text(new)
    with pytest.raises(ValueError):
        jobs._cohort(tmp_path, config, t, cfg, data, bank)
    assert path.read_text() == new
