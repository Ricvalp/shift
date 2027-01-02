"""Intermediate supervision on invented journals and indices, without simulation or fitting."""

import numpy as np
import pytest
import torch

from experiments.peano import design, pushing
from experiments.peano import pushing_jobs as jobs
from experiments.peano.__main__ import parser
from rechunk.artifacts import Journal
from rechunk.recovery import cli, students


def _config(*args):
    return design.configuration(parser().parse_args(["plan", *args, "--intermediate"]))


@pytest.mark.parametrize("profile,n", [("pilot", 1), ("full", 5)])
def test_window_plans_share_inputs_teachers_and_clean_controls(profile, n):
    cfg = _config("pushing", "--profile", profile)
    assert cfg["intermediate"] and cfg["horizons"] == [16]
    assert cfg["geometries"] == ["standard"] and cfg["kinds"] == ["exact"]
    settings = pushing.settings(cfg)
    assert settings["intermediate"] and settings["K"] == 4 and settings["H"] == 16
    stages = design.graph(cfg)
    design.validate(stages)
    inputs, teachers, policies, report = (stage["tasks"] for stage in stages)
    assert [len(stage["tasks"]) for stage in stages] == [n, 16 * n, 20 * n, 1]
    assert set(report[0]["depends"]) == {t["id"] for t in inputs + teachers + policies}
    for seed in cfg["seeds"]:
        by_name = {(t["policy"], t.get("supervision")): t for t in policies if t["seed"] == seed}
        assert {name for name, mode in by_name if mode is None} == {
            "Base",
            "Continued BC",
            "Copied",
            "Duplication",
        }
        for name in (
            "ReCHUNK",
            "Shooting",
            "Direct",
            "Fixed",
            "Matched PATCH",
            "Matched shooting",
            "Paired lift",
            "Paired direct",
        ):
            repeat, shifted = (by_name[name, mode] for mode in ("repeat", "intermediate"))
            assert repeat["depends"] == shifted["depends"]
            assert repeat["depends"][0] == pushing.base_id(seed)
            assert repeat["id"] != shifted["id"]
        common = by_name["Matched PATCH", "repeat"]["depends"]
        assert common == by_name["Matched shooting", "intermediate"]["depends"]
        assert len(common) == 1 + 2 * cfg["shards"]
        assert {t["method"] for t in teachers if t["id"] in common} == {"lift", "shooting"}


@pytest.mark.parametrize(
    "args",
    [
        ("pendulum",),
        ("k8",),
        ("pushing", "--geometries", "pose"),
        ("pushing", "--geometries", "standard", "rotation"),
    ],
)
def test_intermediate_requires_four_action_pushing_and_standard_geometry(args):
    with pytest.raises(ValueError):
        design.graph(_config(*args))


def test_locked_shooting_length_gets_both_window_arms_for_every_model():
    config = _config(
        "pushing",
        "--profile",
        "full",
        "--confirm",
        "--seeds",
        "4400",
        "--geometries",
        "standard",
        "--horizons",
        "16",
        "--shooting-horizon",
        "8",
    )
    stages = design.graph(config)
    design.validate(stages)
    extra = [t for t in stages[2]["tasks"] if t["B"] == 8]
    assert {(t["policy"], t["kind"], t["supervision"]) for t in extra} == {
        ("Shooting", kind, mode)
        for kind in ("exact", "standard", "multistep")
        for mode in ("repeat", "intermediate")
    }


@pytest.mark.parametrize("field,value", [("policy_batch", 126), ("train_times", [73])])
def test_settings_require_equal_halves_and_space_after_first_window(monkeypatch, field, value):
    # 73 + K + H fits in the 96-command demonstration, but 73 + 2K + H does not.
    monkeypatch.setitem(cli.PUSHING, field, value)
    with pytest.raises(ValueError):
        pushing.settings(_config("pushing", "--profile", "full"))


def _invented(root, b):
    cfg = {
        "intermediate": True,
        "K": 4,
        "H": 16,
        "B": b,
        "train_times": [0, 5],
        "draws": 2,
        "suffix_tol": 1e-3,
        "solver": {"endpoint_tol": 1e-6},
    }
    # The last shifted window ends exactly at the last available command.
    data = {"u": np.arange(58).reshape(1, 29, 2) / 1000, "x": np.zeros((1, 30, 8))}
    bank = [
        {
            "id": i,
            "time": cfg["train_times"][i // 4],
            "draw": i // 2 % 2,
            "condition": ("natural", "assisted")[i % 2],
            "prefix": np.zeros((4, 2)),
        }
        for i in range(8)
    ]
    jobs._check_bank(bank, cfg)
    config = {"shards": 2}
    for method, ids, offset in (
        ("lift", {0, 2, 7}, 10),
        ("shooting", {1, 2, 7}, 20),
        ("fixed", set(), 30),
    ):
        for shard in range(config["shards"]):
            name = pushing._teacher_id(42, "standard", b, "standard", method, shard)
            journal = Journal(root / name / "candidates.jsonl")
            for spec in jobs._part(bank, config["shards"], shard):
                i = spec["id"]
                label = dict(spec, method=method, geometry="standard", accepted=i in ids)
                if label["accepted"]:
                    q = spec["time"] + cfg["K"]
                    actions = data["u"][0, q : q + cfg["H"]].copy()
                    actions[:b] = -(offset + i + np.arange(b)[:, None]) / 1000
                    label.update(
                        query=np.full(8, i),
                        replan_query=np.full(8, i + offset),
                        actions=actions,
                        endpoint_error=0,
                        extended_suffix_error=1e-4,
                    )
                journal.get(f"{method}-{i}", lambda label=label: label)
    return config, cfg, data, bank


@pytest.mark.parametrize("b", [8, 16])
def test_teacher_state_and_remaining_commands_use_the_same_sorted_ids(tmp_path, b):
    config, cfg, data, bank = _invented(tmp_path, b)
    for method, policy, want, offset in (
        ("lift", "ReCHUNK", [0, 2, 7], 10),
        ("shooting", "Shooting", [1, 2, 7], 20),
        ("lift", "Matched PATCH", [2, 7], 10),
        ("shooting", "Matched shooting", [2, 7], 20),
    ):
        for mode in ("repeat", "intermediate"):
            task = pushing._student(42, "standard", b, "standard", method, policy, 2, mode)
            (x, u), ids = jobs._cohort(tmp_path, config, task, cfg, data, bank)
            assert ids == want
            n = len(ids)
            assert x.shape == (2 * n, 8) and u.shape == (2 * n, 16, 2)
            for j, i in enumerate(ids):
                q = bank[i]["time"] + 4
                corrected = np.repeat(-(offset + i + np.arange(b))[:, None] / 1000, 2, axis=1)
                # Construct independently as a correction followed by the expert at q+B.
                complete = np.vstack((corrected, data["u"][0, q + b : q + 20]))
                np.testing.assert_array_equal(x[j], i)
                np.testing.assert_array_equal(u[j], complete[:16])
                if mode == "repeat":
                    np.testing.assert_array_equal(x[j + n], x[j])
                    np.testing.assert_array_equal(u[j + n], u[j])
                else:
                    np.testing.assert_array_equal(x[j + n], i + offset)
                    np.testing.assert_array_equal(u[j + n], complete[4:20])


@pytest.mark.parametrize("mode", ["repeat", "intermediate"])
def test_empty_cohort_requests_clean_fallback_and_truncated_reference_fails(tmp_path, mode):
    config, cfg, data, bank = _invented(tmp_path, 16)
    task = pushing._student(42, "standard", 16, "standard", "fixed", "Fixed", 2, mode)
    assert jobs._cohort(tmp_path, config, task, cfg, data, bank) == (None, [])
    data["u"] = data["u"][:, :-1]
    with pytest.raises(ValueError):
        jobs._cohort(tmp_path, config, task, cfg, data, bank)


@pytest.mark.parametrize("b,mode", [(4, "intermediate"), (17, "repeat"), (16, "other")])
def test_window_builder_requires_a_replan_inside_the_correction(b, mode):
    with pytest.raises(ValueError, match="Invalid intermediate supervision"):
        jobs._two_windows({"K": 4, "B": b, "H": 16}, {}, [], mode)


@pytest.mark.parametrize(
    "change",
    [
        {"replan_query": np.zeros(7)},
        {"replan_query": np.full(8, np.nan)},
        {"extended_suffix_error": 0.01},
        {"extended_suffix_error": -1e-5},
        {"extended_suffix_error": np.nan},
    ],
)
def test_corrupt_second_window_metadata_is_rejected(change):
    spec = {"id": 0, "time": 0, "condition": "assisted"}
    cfg = {
        "K": 4,
        "B": 16,
        "H": 16,
        "intermediate": True,
        "suffix_tol": 1e-3,
        "solver": {"endpoint_tol": 1e-6},
    }
    label = dict(
        spec,
        method="lift",
        geometry="standard",
        accepted=True,
        query=np.zeros(8),
        replan_query=np.ones(8),
        actions=np.zeros((16, 2)),
        endpoint_error=0,
        extended_suffix_error=0,
    )
    data = {"u": np.zeros((1, 24, 2))}
    jobs._check_label(label, spec, "lift", "standard", cfg, data)
    with pytest.raises(ValueError):
        jobs._check_label(label | change, spec, "lift", "standard", cfg, data)


@pytest.mark.parametrize("sources", [1, 7])
def test_sampler_preserves_source_draws_and_rng_while_balancing_windows(sources):
    original, control, shifted = (torch.Generator().manual_seed(7) for _ in range(3))
    for _ in range(3):
        expected = torch.randint(sources, (64,), generator=original)
        single = students._added_indices(sources, 64, control, "cpu", False)
        paired = students._added_indices(2 * sources, 64, shifted, "cpu", True)
        assert torch.equal(single, expected)
        assert torch.equal(paired[:32], expected[:32])
        assert torch.equal(paired[32:], expected[32:] + sources)
        assert torch.equal(original.get_state(), shifted.get_state())


@pytest.mark.parametrize("size,count", [(7, 64), (8, 63)])
def test_sampler_rejects_unequal_blocks_or_batches(size, count):
    with pytest.raises(ValueError):
        students._added_indices(size, count, torch.Generator(), "cpu", True)


@pytest.mark.parametrize("method,policy", [("lift", "ReCHUNK"), ("fixed", "Fixed")])
@pytest.mark.parametrize("mode", pushing.WINDOWS)
def test_student_saves_the_actual_training_windows(tmp_path, monkeypatch, method, policy, mode):
    """Use inert fit, evaluation and logging callbacks to exercise worker wiring."""
    from types import SimpleNamespace

    from experiments.peano import pushing_windows
    from rechunk.io import read_json

    config, cfg, data, bank = _invented(tmp_path, 16)
    cfg.update(base_steps=5, policy_batch=128)
    data["goal"] = np.zeros(3)
    config["device"] = "cpu"
    task = pushing._student(42, "standard", 16, "standard", method, policy, 2, mode)
    out = tmp_path / task["id"]
    out.mkdir(parents=True)
    records = {}
    monkeypatch.setattr(jobs, "_load_base", lambda *args: (tmp_path, data, bank))
    monkeypatch.setattr(jobs, "read_json", lambda *args: [])
    monkeypatch.setattr(jobs, "check_groups", lambda *args: None)
    monkeypatch.setattr(students, "load", lambda *args: ({"step": 5}, None))

    def capture(cfg, examples, extra, *args, two_windows):
        records.update(extra=extra, two_windows=two_windows)

    def fake_evaluation(*args):
        rows = [
            {
                "type": split,
                "success": True,
                "final_success": False,
                "min_goal_error": 0.1,
                "dx": 0,
                "dy": 0,
            }
            for split in ("controlled", "natural", "nominal")
        ]
        return rows, {"contact": (0, np.zeros((2, 8)))}

    monkeypatch.setattr(students, "train", capture)
    monkeypatch.setattr(students, "evaluate", fake_evaluation)
    logger = SimpleNamespace(
        movie=lambda *a, **kw: None,
        callback=lambda *a: None,
        metrics=lambda prefix, metrics: records.update(metrics),
    )
    jobs.student(tmp_path, config, task, cfg, out, logger)
    ids = read_json(out / "cohort.json")["ids"]
    assert records["two_windows"] == bool(ids)
    assert records["fallback"] == (method == "fixed")
    assert records["training_windows"] == 2 * len(ids)
    assert records["replan_examples_per_update"] == (32 if ids and mode == "intermediate" else 0)
    labels = jobs._labels(tmp_path, config, task, cfg, data, bank, method)
    pushing_windows.check_rows(out, mode, ids, labels, data["u"][0], 4, 16, 16)
    if ids:
        with np.load(out / "windows.npz") as windows:
            np.testing.assert_array_equal(windows["x"], records["extra"][0])
            np.testing.assert_array_equal(windows["u"], records["extra"][1])
    else:
        assert records["extra"] is None
