"""Invented paired binary events only. No policies, trajectories or tracking."""

import numpy as np
import pytest

from experiments.peano import paths_contrasts as report


@pytest.mark.parametrize(
    "values",
    [[0], [1, 0, 0], [[0, 0]], [np.nan, 0], [1, 2], [0, -1], [1, 0.1]],
)
def test_rejects_nonbinary_or_misaligned_events(values):
    with pytest.raises(ValueError, match="binary"):
        report._events(dict(final_success=values, success=[1, 1]), report.POSE, 2)


def test_passage_counts_an_inherited_collision_as_a_failure():
    scores = dict(
        final_success=[1, 1, 1, 0],
        success=[1, 1, 1, 1],
        safe_final_success=[1, 0, 0, 0],
        collision=[0, 1, 0, 0],
        crossed=[1, 1, 0, 1],
    )
    report._events(scores, report.PASSAGE, 4)
    scores["safe_final_success"][1] = 1
    with pytest.raises(ValueError, match="safe final"):
        report._events(scores, report.PASSAGE, 4)
    scores["success"][0] = 0
    with pytest.raises(ValueError, match="any-frame"):
        report._events(scores, report.PASSAGE, 4)


def _fixture(passage=False, fallback=False):
    """Five fake fits. Controlled deltas in points are +50, −25, 0, +25, 0."""
    long = dict(H=32, B=24, pulse_mm=80)
    short = long if passage else dict(H=16, B=8, pulse_mm=50)
    lock = dict(
        outcome="passage" if passage else "original",
        metric="safe_final_success" if passage else "final_success",
        winners=dict(lift=long, constrained=short, shooting=long, direct=short),
    )
    config = dict(selection=lock, seeds=list(range(11, 16)))
    # Generate the expected inputs independently of the report's policy design.
    cases = []
    for h, b, radius in [(32, 24, 80)] + ([] if passage else [(16, 8, 50)]):
        cases.extend((h, 0, None, m) for m in ("base", "continued"))
        cases.extend(
            (h, b, radius, m)
            for m in (
                "lift",
                "direct",
                "constrained",
                "shooting",
                "shared_constrained",
                "shared_shooting",
                "equal_lift",
                "equal_constrained",
                "equal_shooting",
                "duplicate",
                "copy",
            )
        )
    data = {}
    for s in config["seeds"]:
        for h, b, r, m in cases:
            missing = (
                fallback
                and s == 12
                and h == 32
                and (m == "shooting" or m.startswith(("shared_", "equal_")))
            )
            n = 0 if not b or missing else 2
            for grid in ("heldout", "development"):
                end = [0, 0, 0, 0]
                if m == "shooting" and h == 32:
                    end = [0, 0, 0, 1] if grid == "heldout" else [1, 1, 1, 1]
                if m == "constrained" and h == short["H"] and grid == "heldout":
                    end = [[1, 1, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1]][
                        s - 11
                    ]
                values = np.asarray(end, dtype=np.uint8)
                scores = {}
                for split in ("controlled", "natural") + (("zero",) if grid == "heldout" else ()):
                    event = values if split == "controlled" else np.zeros(2, dtype=np.uint8)
                    ones = np.ones_like(event)
                    scores[split] = dict(labels=n, success=ones, final_success=event)
                    if passage:
                        scores[split].update(
                            final_success=ones,
                            crossed=ones,
                            collision=ones - event,
                            safe_final_success=event,
                        )
                data[grid, s, h, b, r, m] = (scores, missing)
    return config, data


def _match(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


@pytest.mark.parametrize("passage", [False, True])
def test_paired_held_out_intervals_use_fit_differences_and_exact_ties(passage):
    cfg, data = _fixture(passage)
    tables = report.analyze(cfg, data)
    [primary] = _match(tables["deltas"], primary=True)
    key = "delta_" + cfg["selection"]["metric"]
    assert primary["method"] == "constrained" and primary["comparator_method"] == "shooting"
    assert primary["comparison"] == "tuned"
    assert primary["grid"] == "heldout" and primary["split"] == "controlled"
    assert primary["fits"] == 5 and primary["trials_per_fit"] == 4
    assert primary[key + "_pp"] == 10.0
    # t(.975,4) times the sample standard error, in percentage points.
    half = 2.7764451052 * (3250 / 4 / 5) ** 0.5
    assert primary[key + "_lo"] == pytest.approx(10 - half)
    assert primary[key + "_hi"] == pytest.approx(10 + half)
    assert [primary[key + k] for k in ("_positive", "_ties", "_negative")] == [2, 2, 1]
    assert primary["delta_success_pp"] == 0
    assert primary["delta_final_success_pp"] == (0 if passage else 10)
    fits = _match(tables["paired"], primary=True)
    assert [r[key] for r in fits] == [0.5, -0.25, 0, 0.25, 0]
    # A fit can tie while trading one gain for one loss on the same starts.
    assert (
        fits[2]["wins_" + cfg["selection"]["metric"]]
        == fits[2]["losses_" + cfg["selection"]["metric"]]
        == 1
    )
    [old] = _match(
        tables["deltas"],
        comparison="tuned",
        method="constrained",
        comparator_method="shooting",
        grid="development",
        split="controlled",
    )
    assert old[key + "_pp"] == -100 and not old["primary"]
    [zero] = _match(
        tables["deltas"],
        comparison="tuned",
        method="constrained",
        comparator_method="shooting",
        grid="heldout",
        split="zero",
    )
    assert zero[key + "_pp"] == 0 and not zero["primary"]
    output = report.text(cfg, tables)
    assert "2/2/1" in output and "+10.00" in output
    assert "Original offsets" in output
    assert ("Safe final %" in output) is passage


def test_cross_horizon_and_identical_setting_comparisons_are_separate():
    cfg, data = _fixture()
    tables = report.analyze(cfg, data)
    [primary] = _match(tables["deltas"], primary=True)
    assert (primary["H"], primary["B"], primary["pulse_mm"]) == (16, 8, 50)
    assert (primary["comparator_H"], primary["comparator_B"], primary["comparator_pulse_mm"]) == (
        32,
        24,
        80,
    )
    rows = _match(tables["deltas"], grid="heldout", split="controlled")
    matched = _match(rows, comparison="same", method="constrained", comparator_method="shooting")
    assert {r["H"]: r["delta_final_success_pp"] for r in matched} == {16: 35, 32: -25}
    for tag, n in (("equal", 4), ("shared", 2)):
        grouped = _match(rows, comparison=tag)
        assert len(grouped) == n
        assert all(
            r["H"] == r["comparator_H"]
            and r["B"] == r["comparator_B"]
            and r["pulse_mm"] == r["comparator_pulse_mm"]
            for r in grouped
        )
    assert all(r["H"] == r["comparator_H"] for r in _match(rows, comparison="control"))
    assert all(r["H"] == r["comparator_H"] for r in _match(tables["paired"], split="natural"))
    selected = _match(tables["summary"], grid="heldout", split="controlled", selected=True)
    assert (
        len(selected) == 4 and {r["method"] for r in selected} == cfg["selection"]["winners"].keys()
    )


def test_distinct_settings_within_h_do_not_create_duplicate_controls_or_extra_cells():
    cfg, data = _fixture(passage=True)
    winners = cfg["selection"]["winners"]
    winners["constrained"] = dict(H=32, B=16, pulse_mm=80)
    winners["direct"] = dict(H=32, B=24, pulse_mm=50)
    for (grid, seed, h, b, _, m), record in list(data.items()):
        if b:
            data[grid, seed, h, 16, 80, m] = record
            data[grid, seed, h, 24, 50, m] = record
    tables = report.analyze(cfg, data)
    rates = _match(tables["summary"], grid="heldout", split="controlled")
    assert len(rates) == 2 + 11 * 3
    assert {(r["B"], r["pulse_mm"]) for r in rates} == {(0, None), (24, 80), (24, 50), (16, 80)}
    assert len(_match(rates, B=0)) == 2
    [primary] = _match(tables["deltas"], primary=True)
    assert (primary["B"], primary["comparator_B"]) == (16, 24)
    assert _match(
        tables["deltas"],
        split="natural",
        comparison="tuned",
        method="constrained",
        comparator_method="shooting",
    )


def test_fallback_leaves_all_fits_in_operational_score_and_invalidates_tuned_estimate():
    cfg, data = _fixture(fallback=True)
    tables = report.analyze(cfg, data)
    [primary] = _match(tables["deltas"], primary=True)
    assert primary["fits"] == 5 and not primary["available"] and primary["fallback_seeds"] == [12]
    assert primary["operational_delta_final_success_pp"] == 10
    assert all(
        primary["delta_final_success_" + k] is None
        for k in ("pp", "lo", "hi", "positive", "negative", "ties")
    )
    [rate] = _match(
        tables["summary"], grid="heldout", split="controlled", method="shooting", selected=True
    )
    assert rate["final_success_pct"] is None and rate["operational_final_success_pct"] == 25
    [other] = _match(
        tables["deltas"],
        grid="heldout",
        split="controlled",
        method="constrained",
        comparator_method="shooting",
        comparison="same",
        H=16,
    )
    assert other["available"] and other["delta_final_success_pp"] == 35
    assert "| 12 | 0 | BC | — |" in report.text(cfg, tables)


def test_rejects_missing_policy_and_unpaired_split_or_fallback():
    cfg, data = _fixture()
    key = ("development", 11, 32, 24, 80, "shooting")
    scores, _ = data.pop(key)
    with pytest.raises(ValueError, match="Missing"):
        report.analyze(cfg, data)
    data[key] = (scores, True)
    with pytest.raises(ValueError, match="fallback"):
        report.analyze(cfg, data)
    del scores["natural"]
    with pytest.raises(ValueError, match="splits"):
        report.analyze(cfg, data)


@pytest.mark.parametrize("method", ["shared_shooting", "equal_lift"])
def test_rejects_mismatched_training_pool_sizes(method):
    cfg, data = _fixture()
    for grid in report.GRIDS:
        scores, _ = data[grid, 11, 32, 24, 80, method]
        for values in scores.values():
            values["labels"] = 1
    with pytest.raises(ValueError, match="training pools"):
        report.analyze(cfg, data)
