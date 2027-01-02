"""Accounting on invented retry records only. No plant, training or tracking."""

import csv
from types import SimpleNamespace

import pytest

from experiments.peano.pushing_retry_report import summarize, write_report


def _cost(seconds):
    return {"seconds": seconds, "model_calls": seconds * 5, "derivative_calls": seconds * 2}


def _case(seed, radius, proposal, second, third=None):
    def row(cap, reason, seconds):
        return {
            "seed": seed,
            "pulse_mm": radius,
            "id": proposal,
            "time": 12,
            "cap": cap,
            "accepted": reason == "ok",
            "executed": cap != 128,
            "reason": reason,
            "steps": cap if reason == "step_limit" else cap // 2,
            "s": 1 if reason == "ok" else cap / 4096,
            "endpoint_error": 1e-8 if reason == "ok" else None,
            **_cost(seconds),
        }

    original, stage = row(128, "step_limit", 2), row(512, second, 6)
    final = row(2048, third, 11) if third else dict(stage, cap=2048, executed=False)
    return [original, stage, final]


@pytest.fixture
def records():
    rows = [
        *_case(1, 25, 0, "ok"),
        *_case(1, 25, 1, "step_limit", "ok"),
        *_case(1, 25, 2, "step_limit", "step_limit"),
        *_case(1, 25, 3, "qp_failed"),
        *_case(2, 50, 0, "step_limit", "integration"),
    ]
    baseline = [
        {"seed": s, "pulse_mm": r, "attempted": 10, "accepted": n, **_cost(40)}
        for s, r, n in [(1, 25, 6), (2, 25, 10), (1, 50, 10), (2, 50, 8)]
    ]
    return rows, baseline


def test_replacement_budget_distinct_from_actual_replay_costs(records):
    rows, baseline = records
    result = summarize(rows, baseline)
    assert result == summarize(reversed(rows), reversed(baseline))
    assert len(result["attempts"]) == 15
    assert len(result["seeds"]) == 12
    first, second, final, *other = result["summary"]
    assert [r["fits"] for r in other] == [2] * 3
    assert [r["cap"] for r in other] == [128, 512, 2048]
    assert [r["step_limit"] for r in (first, second, final)] == [4, 2, 1]
    assert [r["accepted"] for r in (first, second, final)] == [16, 17, 18]
    assert [r["gain_pp"] for r in (first, second, final)] == [0, 5, 10]
    assert [r["new_recoveries"] for r in (first, second, final)] == [0, 1, 1]
    assert (final["coverage_pct"], final["recovered"], final["executed"]) == (90, 2, 2)
    assert final["other_selected_failures"] == 1
    assert other[-1]["other_selected_failures"] == other[-1]["unchanged_rejections"] == 1
    assert [r["reason"] for r in result["rejections"] if r["cap"] == 2048] == [
        "qp_failed",
        "step_limit",
        "integration",
    ]
    for field, multiplier in _cost(1).items():
        assert first[f"fixed_{field}"] == 80 * multiplier
        assert second[f"fixed_{field}"] == (80 - 4 * 2 + 4 * 6) * multiplier
        assert final[f"fixed_{field}"] == (80 - 4 * 2 + 2 * 6 + 2 * 11) * multiplier
        assert second[f"retry_{field}"] == 4 * 6 * multiplier
        assert final[f"retry_{field}"] == 2 * 11 * multiplier
        assert final[f"cumulative_retry_{field}"] == (4 * 6 + 2 * 11) * multiplier


@pytest.mark.parametrize(
    "index,change",
    [
        (0, {"executed": True}),
        (0, {"reason": "integration"}),
        (0, {"s": float("inf")}),
        (0, {"s": 1}),
        (0, {"steps": 127}),
        (1, {"endpoint_error": float("nan")}),
        (1, {"endpoint_error": None}),
        (1, {"accepted": False}),
        (1, {"executed": False}),
        (1, {"steps": 513}),
        (1, {"model_calls": -1}),
        (1, {"seconds": -1}),
        (1, {"time": 4}),
        (1, {"seed": 3}),
        (1, {"pulse_mm": 80}),
        (1, {"id": 5}),
        (2, {"seconds": 0}),
        (2, {"executed": True}),
        (5, {"executed": False}),
        (5, {"steps": 511}),
    ],
)
def test_inconsistent_caps_or_measurements_rejected(records, index, change):
    rows, baseline = records
    rows[index].update(change)
    with pytest.raises(ValueError):
        summarize(rows, baseline)


def test_missing_duplicate_or_impossible_counts_rejected(records):
    rows, baseline = records
    for changes, groups in [
        (rows[:-1], baseline),
        (rows + rows[:1], baseline),
        (rows, baseline + baseline[:1]),
        (rows, baseline[1:]),
        (rows, [dict(baseline[0], seconds=1), *baseline[1:]]),
        (rows, [dict(baseline[0], accepted=7), *baseline[1:]]),
    ]:
        with pytest.raises(ValueError):
            summarize(changes, groups)


def test_report_outputs_and_metrics(records, tmp_path):
    metrics = {}
    write_report(tmp_path, *records, SimpleNamespace(metrics=metrics.__setitem__))
    assert len(metrics) == 6 and metrics["budget/r025/cap2048"]["accepted"] == 18
    assert metrics["budget/r050/cap512"]["fixed_seconds"] == 84
    for name, count in (("summary", 6), ("seeds", 12), ("attempts", 15), ("rejections", 8)):
        with (tmp_path / f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == count
    text = (tmp_path / "report.md").read_text()
    assert "| 25 | 2048 | 18 / 20 | 90.00% | +10.00 | 1 / 2 | 1 | 1 |" in text
    assert "63.00 summed solver seconds" in text
