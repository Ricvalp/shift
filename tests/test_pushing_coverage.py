"""Accounting for invented proposal records, with no simulation or fitting."""

import pytest

from experiments.peano.pushing_coverage import BENEFITS, summarize


def _key(method):
    return "exact", 16, "standard", method


def _audits():
    def row(method, i, reason, gain):
        return {
            "id": str(i),
            "method": method,
            "time": str(i // 2),
            "condition": "assisted" if i % 2 else "natural",
            "accepted": reason == "ok",
            "reason": reason,
            "bounded_attempted": str(method == "constrained" and i in {1, 3}),
            "active_bounds": str(2 * i) if method == "constrained" and reason == "ok" else "",
            "solver_seconds": 1 if reason == "ok" else 5,
            "model_calls": 5 * i,
            "derivative_calls": i,
            **{k: gain * j for j, k in enumerate(BENEFITS, 1)},
        }

    return {
        _key(method): {i: row(method, i, reason, gain) for i, (reason, gain) in enumerate(values)}
        for method, values in {
            "lift": [("ok", 4), ("bounds", 0), ("rank", 0), ("bounds", 0)],
            "constrained": [("ok", 4), ("ok", -1), ("rank", 0), ("integration", 0)],
            "shooting": [("ok", 2), ("limit", 0), ("ok", 7), ("limit", 0)],
        }.items()
    }


def test_coverage_counts_unconditional_work_and_failed_restarts():
    tables = summarize(3321, 50, _audits())
    assert all(
        row["seed"] == 3321 and row["pulse_mm"] == 50 for rows in tables.values() for row in rows
    )
    coverage = {(r["method"], r["condition"]): r for r in tables["coverage"]}
    assert len(coverage) == 9
    row = coverage["constrained", "pooled"]
    assert (row["accepted"], row["attempted"], row["acceptance"]) == (2, 4, 0.5)
    assert (row["bounded_attempted"], row["bounded_accepted"]) == (2, 1)
    assert row["accepted_with_active_bounds"] == 1
    assert row["mean_active_bounds"] == 1
    assert coverage["lift", "pooled"]["accepted_with_active_bounds"] is None
    assert row["mean_solver_seconds"] == 3
    assert row["mean_model_calls"] == 7.5
    assert row["mean_handoff_benefit"] == 1.5
    assert coverage["lift", "assisted"]["mean_end_benefit"] is None
    assert coverage["shooting", "natural"]["bounded_attempted"] == 0
    for (method, condition), summary in coverage.items():
        counts = [
            r for r in tables["rejections"] if r["method"] == method and r["condition"] == condition
        ]
        assert sum(r["rejected"] for r in counts) == summary["attempted"] - summary["accepted"]
        assert (
            sum(r["bounded_rejected"] for r in counts)
            == summary["bounded_attempted"] - summary["bounded_accepted"]
        )


def test_pairing_by_id_keeps_gains_separate_from_changes_in_coverage():
    audits = _audits()
    audits[_key("shooting")] = dict(reversed(audits[_key("shooting")].items()))
    overlap = {
        (r["method"], r["comparator"], r["condition"]): r
        for r in summarize(123, 80, audits)["overlap"]
    }
    assert len(overlap) == 9
    row = overlap["constrained", "shooting", "pooled"]
    assert (row["shared"], row["gained"], row["lost"], row["neither"]) == (1, 1, 1, 1)
    assert row["delta_handoff_benefit"] == 2
    assert row["delta_end_benefit"] == 4
    assert row["method_handoff_benefit"] == 4
    assert row["comparator_handoff_benefit"] == 2
    assert overlap["constrained", "lift", "pooled"]["delta_handoff_benefit"] == 0
    assert overlap["constrained", "lift", "assisted"]["delta_end_benefit"] is None


@pytest.mark.parametrize(
    "method,i,change",
    [
        ("constrained", 0, {"reason": "integration", "accepted": False}),
        ("constrained", 0, {"handoff_rotation_benefit_rad": 0.3}),
        ("constrained", 2, {"bounded_attempted": "True"}),
        ("constrained", 1, {"bounded_attempted": "False"}),
        ("constrained", 3, {"bounded_attempted": "False", "reason": "bounds"}),
        ("constrained", 3, {"bounded_attempted": ""}),
        ("constrained", 1, {"active_bounds": "33"}),
        ("shooting", 2, {"time": "123"}),
        ("shooting", 1, {"condition": "natural"}),
        ("shooting", 1, {"accepted": True}),
        ("lift", 0, {"solver_seconds": -1}),
    ],
)
def test_invalid_audit_fails_closed(method, i, change):
    audits = _audits()
    audits[_key(method)][i].update(change)
    with pytest.raises(ValueError):
        summarize(123, 25, audits)


def test_partial_pairing_fails_closed():
    audits = _audits()
    del audits[_key("lift")][1]
    with pytest.raises(ValueError, match="Unpaired"):
        summarize(123, 25, audits)
