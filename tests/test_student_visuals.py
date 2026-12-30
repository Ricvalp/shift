"""Pure selection rules on invented metadata. No plant, checkpoint or figure paths."""

from types import SimpleNamespace

import pytest

from experiments.pendulum_students import design, visuals


def _records(*stages):
    cfg, tasks = design.build(
        SimpleNamespace(
            stages=stages,
            profile="full",
            baseline_only=False,
            seeds=[3321, 3322],
            pools=design.POOLS,
            arms=design.ARMS,
            blocks=design.BLOCKS,
            prefixes=[1, 4],
        )
    )
    records = [t for t in tasks.values() if t["stage"] == "eval"]
    if cfg["split"] == "diagnostic":
        for t in records:
            if t["arm"] != "historical":
                t["pool"] = "diagnostic"
    return records


def test_replays_do_not_rank_outcomes_or_mix_seeds_blocks_or_pools():
    records = _records("chunk", "single")
    for t in records:
        # Even if the first seed and predetermined setting are unappealing.
        t["hold"] = t["seed"] > 3321 or t["pool"] == "matched" or t["K"] == 1
    series = dict(visuals._series(records[::-1], False))
    assert set(series) == {"h1-k1-b64-natural", "h64-k4-b64-natural"}
    for group in series.values():
        for role, contrast in (("clean", "continued"), ("perturbed", "shooting")):
            panels = visuals._panels(group, False, role)
            assert [t["arm"] for t in panels] == ["base", contrast, "lift", "constrained"]
            assert {t["seed"] for t in panels} == {3321}
            assert {t["B"] for t in panels} == {0, 64}
            assert {t["pool"] for t in panels} == {"control", "natural"}


def test_incomplete_chunk_prefers_available_student_over_unrelated_control():
    records = _records("chunk")
    partial = [
        t
        for t in records
        if t["arm"] == "base"
        or (
            t["H"] == 16
            and t["K"] == 1
            and t["seed"] == 3322
            and t["pool"] == "matched"
            and t["arm"] == "direct"
        )
    ]
    [(stem, group)] = list(visuals._series(partial, False))
    assert stem == "h16-k1-b16-matched"
    chosen = visuals._panels(group, False, "clean")
    assert [t["arm"] for t in chosen] == ["base", "direct"]
    assert {(t["H"], t["K"], t["seed"]) for t in chosen} == {(16, 1, 3322)}
    [(stem, group)] = list(visuals._series([t for t in partial if t["arm"] == "base"], False))
    assert stem == "h64-k4-b0-control"
    assert len(visuals._panels(group, False, "clean")) == 1


def test_diagnostic_archived_only_and_training_snapshots():
    records = _records("diagnose")
    [(stem, group)] = list(visuals._series(records[::-1], True))
    assert stem == "diagnostic-n8"
    chosen = visuals._panels(group, True, "probe")
    assert {t["count"] for t in chosen} == {8}
    assert [visuals._label(t) for t in chosen] == [
        "Archived BC",
        "200 updates",
        "800 updates",
        "3200 updates",
    ]
    assert {t["seed"] for t in chosen} == {3321}
    [(stem, group)] = list(visuals._series(chosen[:1], True))
    assert visuals._panels(group, True, "perturbed") == chosen[:1]


def test_episode_selection_is_fixed_and_missing_or_duplicate_branch_is_an_error():
    bank = {
        "split": "diagnostic",
        "anchors": [100, 350],
        "radii": [0.5, 1, 2, 4],
        "cases": [
            {"role": "clean", "episode": 1},
            {"role": "clean", "episode": 0},
            {"role": "perturbed", "episode": 0, "time": 100, "radius": 1},
            {"role": "perturbed", "episode": 0, "time": 350, "radius": 4},
            {"role": "perturbed", "episode": 0, "time": 100, "radius": 4},
            {"role": "probe", "dtheta": 0.08, "domega": 0.4},
        ],
    }
    assert visuals._cases(bank) == [bank["cases"][i] for i in [1, 4, 5]]
    for replacement in [[], [bank["cases"][-1]] * 2]:
        with pytest.raises(ValueError, match="single playback"):
            visuals._cases(dict(bank, cases=bank["cases"][:-1] + replacement))
