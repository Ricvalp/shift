"""Constrained pushing plans, fake samples and invented label journals only."""

from itertools import product

import numpy as np
import pytest

from experiments.peano import design, pushing
from experiments.peano import pushing_bounds as bounds
from experiments.peano import pushing_jobs as jobs
from experiments.peano.__main__ import parser
from rechunk.artifacts import Journal
from rechunk.io import digest, seed
from rechunk.recovery import students


def _config(study="pushing", *args):
    return design.configuration(parser().parse_args(["plan", study, "--constrained", *args]))


@pytest.mark.parametrize("profile,n", [("pilot", 1), ("full", 5)])
def test_exact_paired_study_owns_every_shard_once(profile, n):
    config = _config("pushing", "--profile", profile)
    assert config["pulses_mm"] == [25, 50, 80]
    cfg = pushing.settings(config)
    assert (cfg["K"], cfg["B"], cfg["H"]) == (4, 16, 16)
    assert cfg["train_pulse"] == 0.025 and not cfg.get("intermediate")
    stages = design.graph(config)
    design.validate(stages)
    inputs, teachers, policies, report = (stage["tasks"] for stage in stages)
    assert [len(stage["tasks"]) for stage in stages] == [n, 36 * n, 32 * n, 1]
    assert set(report[0]["depends"]) == {t["id"] for t in inputs + teachers + policies}
    for fit in config["seeds"]:
        base = pushing.base_id(fit)
        controls = [p for p in policies if p["seed"] == fit and "pulse_mm" not in p]
        assert [p["policy"] for p in controls] == ["Base", "Continued BC"]
        assert all(p["depends"] == [base] for p in controls)
        for radius in config["pulses_mm"]:
            group = [t for t in teachers if t["seed"] == fit and t["pulse_mm"] == radius]
            assert {(t["method"], t["shard"]) for t in group} == set(
                product(("lift", "constrained", "shooting"), range(4))
            )
            for t in group:
                assert (t["kind"], t["B"], t["geometry"]) == ("exact", 16, "standard")
                assert t["depends"] == [base] and f"/r{radius:03d}/" in t["id"]
            fits = [p for p in policies if p["seed"] == fit and p.get("pulse_mm") == radius]
            assert {p["policy"] for p in fits} == set(bounds.POOLS)
            for p in fits:
                assert f"/r{radius:03d}/" in p["id"] and "supervision" not in p
                source, methods = bounds.POOLS[p["policy"]]
                assert p["method"] == source
                assert set(p["depends"]) == {base} | {
                    t["id"] for t in group if t["method"] in methods
                }


@pytest.mark.parametrize(
    "args",
    [
        ("k8",),
        ("pendulum",),
        ("pushing", "--intermediate"),
        ("pushing", "--profile", "full", "--confirm"),
        ("pushing", "--kinds", "exact", "multistep"),
        ("pushing", "--geometries", "pose"),
        ("pushing", "--horizons", "8"),
        ("pushing", "--shooting-horizon", "16"),
    ],
)
def test_incompatible_studies_rejected_at_plan(args):
    with pytest.raises(ValueError):
        design.graph(_config(*args))


@pytest.mark.parametrize("radii", [[], [25, 50], [25, 80, 50], [25, 25, 80], [25.0, 50, 80]])
def test_radii_locked_in_graph(radii):
    with pytest.raises(ValueError):
        design.graph(dict(_config(), pulses_mm=radii))


@pytest.fixture
def banks(monkeypatch):
    cfg = {"train_times": [0, 2], "draws": 2, "train_pulse": 0.025, "K": 4}
    data = {"x": np.arange(24).reshape(1, 3, 8)}
    calls = []

    def fake_sample(base, x, settings, rng):
        calls.append(x)
        # Every nonzero pulse clips at least one of the opposite corners.
        commands = np.zeros((len(x), 16, 2))
        commands[:, 0] = 0.25
        commands[:, 1] = -0.25
        return commands

    monkeypatch.setattr(students, "sample", fake_sample)
    raw = students.proposal_banks(cfg, data, None, 123, [0.025, 0.05, 0.08])
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], data["x"][0, [0, 0, 2, 2]])
    assert digest(raw[0.025]) == digest(students.proposals(cfg, data, None, 123))
    return {r: raw[r / 1000] for r in bounds.PULSES}


def test_paired_commands_are_scaled_before_clipping_and_sharded_as_pairs(banks):
    stats = bounds.check_banks(banks, 4, 0.25)
    for r in stats:
        radius = r["pulse_mm"]
        assert r["pairs"] == 4 and r["clipped_natural"] == 0 and r["clipped_assisted"] == 4
        assert 0 < r["applied_mm_s"] < r["requested_mm_s"] <= radius
        assert r["requested_mm_s"] == pytest.approx(stats[0]["requested_mm_s"] * radius / 25)
        bank = banks[radius]
        jobs._check_bank(bank, {"K": 4, "train_times": [0, 2], "draws": 2})
        assert [[s["id"] for s in jobs._part(bank, 3, i)] for i in range(3)] == [
            [0, 1, 6, 7],
            [2, 3],
            [4, 5],
        ]


@pytest.mark.parametrize("error", ["missing", "natural", "pulse", "duration", "excess", "applied"])
def test_mismatched_bank_or_invalid_pulse_rejected(banks, error):
    natural, assisted = banks[50][:2]
    if error == "missing":
        del banks[50]
    elif error == "natural":
        natural["requested"][3, 0] += 0.01
        assisted["requested"][3, 0] += 0.01
    elif error == "pulse":
        assisted["requested"] = 2 * natural["requested"] - assisted["requested"]
    elif error == "duration":
        assisted["requested"][3] = natural["requested"][3]
    elif error == "excess":
        assisted["requested"] = natural["requested"] + [0.04, 0.04]
    for s in (natural, assisted):
        s["prefix"] = np.clip(s["requested"], -0.25, 0.25)
    if error == "applied":
        assisted["prefix"][3] = 0
    with pytest.raises(ValueError):
        bounds.check_banks(banks, 4, 0.25)


ACCEPTED = {"lift": [2, 4], "constrained": [1, 2, 4, 7], "shooting": [2, 3, 7]}


def _journals(root, bank, *, corrupt=None):
    for index, method in enumerate(ACCEPTED):
        for shard in range(2):
            folder = pushing._teacher_id(42, "exact", 16, "standard", method, shard, 50)
            journal = Journal(root / folder / "candidates.jsonl")
            for spec in jobs._part(bank, 2, shard):
                i = spec["id"]
                changed = method == "shooting" and i == 2
                radius = 25 if changed and corrupt == "radius" else 50
                label = dict(
                    spec,
                    method=method,
                    geometry="standard",
                    accepted=i in ACCEPTED[method],
                    proposal_digest=digest((radius, spec)),
                    query=np.full(8, 99 if changed and corrupt == "query" else i),
                    actions=np.full((16, 2), (index * 10 + i) / 1000),
                    endpoint_error=0,
                )
                journal.get(f"{method}-{i}", lambda label=label: label)


def _cohort(root, bank, name):
    cfg = {"K": 4, "B": 16, "H": 16, "pulse_mm": 50, "solver": {"endpoint_tol": 1e-6}}
    data = {"u": np.zeros((1, 25, 2))}
    source = bounds.POOLS[name][0]
    task = pushing._student(42, "exact", 16, "standard", source, name, 2, pulse_mm=50)
    return jobs._cohort(root, {"shards": 2}, task, cfg, data, bank)


def test_pools_select_paired_rows_and_keep_each_teachers_commands(tmp_path, banks):
    _journals(tmp_path, banks[50])
    wanted = {name: ACCEPTED[m] for m, name in bounds.PRIMARY.items()}
    wanted.update({name: [2] for name in bounds.MATCHED["lift"]})
    wanted.update({name: [2, 7] for name in bounds.MATCHED["constrained"]})
    for m, name in bounds.EQUAL.items():
        ranked = sorted(ACCEPTED[m], key=lambda i: seed("pushing-equal-count", 42, i))
        wanted[name] = sorted(ranked[:2])
    for name, expected in wanted.items():
        (x, u), ids = _cohort(tmp_path, banks[50], name)
        assert ids == expected
        offset = 10 * list(ACCEPTED).index(bounds.POOLS[name][0])
        for j, i in enumerate(ids):
            np.testing.assert_array_equal(x[j], i)
            np.testing.assert_array_equal(u[j], (offset + i) / 1000)


@pytest.mark.parametrize("error", ["query", "radius", "prefix"])
def test_journals_must_bind_the_exact_pulse_and_query(tmp_path, banks, error):
    _journals(tmp_path, banks[50], corrupt=error)
    if error == "prefix":
        banks[50][2]["prefix"][3, 0] = 0.1
    with pytest.raises(ValueError):
        _cohort(tmp_path, banks[50], bounds.MATCHED["constrained"][0])


def test_empty_matched_and_equal_count_pools_use_fallback(tmp_path, banks, monkeypatch):
    monkeypatch.setitem(ACCEPTED, "shooting", [])
    _journals(tmp_path, banks[50])
    for name in (*bounds.MATCHED["lift"], *bounds.MATCHED["constrained"], *bounds.EQUAL.values()):
        assert _cohort(tmp_path, banks[50], name) == (None, [])


def test_equal_priority_shared_across_methods_radii_and_input_order():
    pools = {"lift": [2, 1, 5, 6], "constrained": [6, 5, 1, 2], "shooting": [2, 4]}
    selected = []
    for radius, method in product(bounds.PULSES, ("lift", "constrained")):
        task = {"seed": 12, "method": method, "policy": bounds.EQUAL[method], "pulse_mm": radius}
        selected.append(bounds.select_ids(task, pools))
    assert len(selected[0]) == 2 and selected[0] == sorted(selected[0])
    assert all(ids == selected[0] for ids in selected)
    with pytest.raises(ValueError):
        bounds.select_ids(task, {"lift": [1], "constrained": [1]})


def test_bound_counts_checked_against_journal_and_physical_units():
    diag = dict(bounded_attempted=True, active_bounds=2, active_tol=1e-8)
    common = dict(accepted=True, reason="ok", proposal_digest="mock")
    u = np.zeros((16, 2))
    u[0, 0] = -0.25
    u[-1, 1] = 0.25 * (1 - 1e-9)
    label = dict(**common, method="constrained", actions=u, diagnostics=diag)
    row = dict(**common, bounded_attempted="True", active_bounds="2")
    jobs._check_decision(label, row, "mock")
    with pytest.raises(ValueError, match="Bound diagnostics"):
        jobs._check_decision(label, dict(row, bounded_attempted="False"), "mock")
    u[-1, 1] = 0.25 * (1 - 2e-8)
    with pytest.raises(ValueError, match="Incorrect active"):
        jobs._check_decision(label, row, "mock")
