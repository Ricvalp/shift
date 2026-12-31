"""Invented records only. No models or dynamics are imported."""

import pytest

from experiments.pendulum_learned.report import METHODS, summarize


def _records():
    cfg = dict(horizons=[1, 64], restarts=2)
    starts = [
        dict(start=i, episode_id=9 if i == 3 else 7, radius=0.5, one_step_status="unresolved")
        for i in range(4)
    ]
    rows = {}
    for i in range(4):
        for h in cfg["horizons"]:
            for m in METHODS:
                for j in range(2 if m == "shooting" else 1):
                    rows[i, m, h, j] = dict(
                        start=i,
                        method=m,
                        horizon=h,
                        restart=j,
                        first=False,
                        model_valid=False,
                        valid=False,
                        radius=0.5,
                        one_step="unresolved",
                        reason="model_miss",
                    )

    def accept(i, method, h, j=0, *, valid=True, first=True, delta=1):
        rows[i, method, h, j].update(
            first=first, model_valid=True, valid=valid, delta=delta, reason="ok"
        )

    accept(0, "shooting", 1, valid=False)
    accept(0, "shooting", 1, 1, first=False)  # Cannot rescue the first restart.
    accept(0, "shooting", 64, delta=0)
    accept(2, "shooting", 1, 1)
    rows[3, "shooting", 1, 0].update(valid=True, delta=1)  # Rejected by the model.
    accept(0, "constrained", 64)
    accept(1, "constrained", 1, valid=None)
    accept(1, "constrained", 64)
    accept(2, "constrained", 64, valid=None)
    accept(3, "constrained", 1, delta=-1)
    accept(3, "constrained", 64, valid=False)
    return list(reversed(rows.values())), dict(starts=starts), cfg


def test_restart_selection_and_horizon_scopes():
    tables = summarize(*_records())
    counts = {(r["scope"], r["method"]): r for r in tables["coverage"]}
    assert len(counts) == 5 * len(METHODS)
    for r in counts.values():
        assert r["starts"] == 4
        assert r["accepted"] == r["recovered"] + r["audit_missing"] + r["failed_replay"]
    assert counts["first", "shooting"]["recovered"] == 1
    assert counts["first", "shooting"]["failed_replay"] == 1
    assert counts["any", "shooting"]["recovered"] == 2
    assert counts["any", "shooting"]["useful"] == 1
    assert counts["multi", "shooting"]["useful"] == 0
    assert counts["any", "constrained"]["recovered_pct"] == 75
    assert counts["any", "constrained"]["useful"] == 2
    assert counts["any", "constrained"]["audit_missing"] == 1
    assert counts["first", "constrained"]["audit_missing"] == 2
    assert counts["h64", "constrained"]["failed_replay"] == 1
    assert counts["h64", "constrained"]["recovered"] == 2


def test_paired_differences_and_unequal_episode_sizes():
    rows, bank, cfg = _records()
    tables = summarize(rows, bank, cfg)
    pairs = {(r["scope"], r["comparator"]): r for r in tables["paired"]}
    pair = pairs["any", "shooting"]
    assert (pair["constrained"], pair["baseline"], pair["gain_pp"]) == (3, 2, 25)
    assert (pair["both"], pair["constrained_only"], pair["baseline_only"], pair["neither"]) == (
        1,
        2,
        1,
        0,
    )
    assert pairs["any", "lift"]["gain_pp"] == 75
    assert pairs["h1", "shooting"]["gain_pp"] == 0
    episodes = {
        r["episode_id"]: r
        for r in tables["episodes"]
        if r["scope"] == "any" and r["comparator"] == "shooting"
    }
    assert episodes[7]["loo_starts"] == 1 and episodes[7]["loo_gain_pp"] == 100
    assert episodes[9]["loo_starts"] == 3 and episodes[9]["loo_gain_pp"] == 0
    bank["starts"][-1]["episode_id"] = 7
    assert all(r["loo_gain_pp"] is None for r in summarize(rows, bank, cfg)["episodes"])


@pytest.mark.parametrize(
    "changes",
    [
        dict(first=True),
        dict(first=0),
        dict(start=False),
        dict(horizon=1.0),
        dict(restart=True),
        dict(restart=2),
        dict(radius=2),
        dict(one_step="infeasible"),
        dict(valid="False"),
        dict(model_valid=1),
        dict(delta=None),
    ],
)
def test_misaligned_records_fail(changes):
    rows, bank, cfg = _records()
    later = next(r for r in rows if r["model_valid"] and not r["first"])
    later.update(changes)
    with pytest.raises(ValueError):
        summarize(rows, bank, cfg)


def test_no_missing_or_duplicate_attempts():
    rows, bank, cfg = _records()
    for invalid in (rows[1:], rows + [rows[0]], rows + [dict(rows[0], method="other")]):
        with pytest.raises(ValueError):
            summarize(invalid, bank, cfg)
    with pytest.raises(ValueError):
        summarize(rows, bank, dict(cfg, horizons=[64, 1]))
    del rows[0]["valid"]
    with pytest.raises(ValueError, match="Missing attempt fields"):
        summarize(rows, bank, cfg)
