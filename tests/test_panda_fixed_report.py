"""Saved-result comparisons on invented records. No simulators or learned models."""

import csv
import json
from copy import deepcopy

import pytest

from experiments.panda.fixed_report import compare
from rechunk.recovery.telemetry import Logger


def _errors(scale):
    return dict(state_4=scale, state_8=scale / 2, cube_mm_4=scale * 2, cube_mm_8=scale * 4)


def _row(i, methods, *, fit=4320, phase="approach", fixed=False):
    results = {}
    for method in ("lift", "direct", "constrained", "shooting"):
        ok = method in methods
        reason = "ok" if ok else ("no_drift" if i == 0 else "incompatible")
        results[method] = dict(
            ok=ok,
            reason=reason,
            native=_errors(i + 2) if ok else None,
            diagnostics=dict(
                eligible=reason != "no_drift",
                model_calls=10 + i,
                derivative_calls=i,
                seconds=i + 1,
                incremental_seconds=0 if method == "constrained" else i + 1,
                bounded_attempted=False,
            ),
        )
    t = {"approach": 40, "closure": 66, "lift": 98}[phase]
    kind = "natural" if i % 2 == 0 else "assisted"
    return dict(
        id=f"s{fit}-t{t}-{i}-{kind}",
        t=t,
        q=t + 4,
        phase=phase,
        kind=kind,
        prefix=[[i * 0.01] * 7 + [float(fixed)] for _ in range(4)],
        unchanged=_errors(5 if fixed else 1),
        results=results,
    )


def _read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _entry(path, **filters):
    [row] = [row for row in _read(path) if all(row[k] == v for k, v in filters.items())]
    return row


def test_paired_id_acceptance_uses_all_proposals_and_local_baselines(tmp_path):
    original = [_row(i, ["shooting"] if i in (0, 1) else []) for i in range(4)]
    fixed = [_row(i, ["shooting"] if i in (1, 2) else [], fixed=True) for i in reversed(range(4))]
    # A second phase with a distinct sample count catches unweighted averaging.
    original.append(_row(0, [], phase="closure"))
    fixed.append(_row(0, ["shooting"], phase="closure", fixed=True))
    compare(original, fixed, tmp_path, Logger(tmp_path, "fixed"))
    assert len(_read(tmp_path / "decisions.csv")) == 2 * 4 * 5
    info = dict(phase="approach", method="shooting")
    paired = _entry(tmp_path / "comparison.csv", **info)
    for k in ("gained", "lost", "common", "neither"):
        assert int(paired[k]) == 1
    assert paired["attempts"] == "4" and paired["fixed"] == paired["original"] == "2"
    assert (
        _entry(tmp_path / "comparison.csv", phase="all", method="shooting")["difference_pp"]
        == "20.0"
    )
    # Same IDs can have different baselines, including a change in gain sign.
    old = _entry(tmp_path / "transfer.csv", condition="original", **info)
    new = _entry(tmp_path / "transfer.csv", condition="fixed", **info)
    assert float(old["gain_state_4"]) == -1.5
    assert float(new["gain_state_4"]) == 1.5
    assert float(old["common_gain_state_4"]) == -2
    assert float(new["common_gain_state_4"]) == 2
    assert float(new["gain_cube_mm_8"]) == 6
    assert float(new["mean_model_calls"]) == 11.5 and float(new["mean_seconds"]) == 2.5
    assert new["no_drift"] == "1" and new["eligible"] == "3"
    assert json.loads(new["rejections"]) == {"no_drift": 1, "incompatible": 1}
    empty = _entry(tmp_path / "transfer.csv", condition="fixed", phase="all", method="lift")
    assert (
        empty["no_labels"] == "True" and empty["gain_state_4"] == empty["common_gain_state_4"] == ""
    )
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    metrics = {k: v for row in records for k, v in row.items()}
    assert metrics["comparison/approach/shooting/lost"] == 1
    assert metrics["transfer/fixed/approach/shooting/no_drift"] == 1
    assert "transfer/fixed/all/lift/gain_state_4" not in metrics
    assert metrics["pools/s4320/paired_constrained/empty"] == 1
    text = (tmp_path / "report.md").read_text()
    assert "no_drift (1)" in text and "| all | CCIL-MS | 2/5 | 3/5 | +20.00 |" in text
    assert "| 4320 | PATCH | 0 (empty) |" in text


def test_matched_pools_intersect_ids_within_each_seed(tmp_path):
    fixed = [
        _row(1, ["lift", "constrained", "direct"], fixed=True),
        _row(2, ["shooting", "constrained"], fixed=True),
        _row(1, ["lift", "constrained"], fit=4321, fixed=True),
        _row(2, ["shooting", "direct"], fit=4321, fixed=True),
    ]
    compare(fixed, fixed, tmp_path, Logger(tmp_path, "fixed"))
    path = tmp_path / "pools.csv"
    for pool, i in [("shared_lift", 0), ("paired_constrained", 1)]:
        row = _entry(path, fit="4320", pool=pool)
        assert row["labels"] == "1" and json.loads(row["ids"]) == [fixed[i]["id"]]
        assert _entry(path, fit="4321", pool=pool)["empty"] == "True"


@pytest.mark.parametrize("defect", ["id", "duplicate", "arm", "kind", "method", "nan", "status"])
def test_incomparable_rows_fail_before_reporting(tmp_path, defect):
    original = [_row(0, ["direct"])]
    fixed = deepcopy(original)
    if defect == "id":
        fixed[0]["id"] += "x"
    if defect == "duplicate":
        fixed.append(fixed[0])
    if defect == "arm":
        fixed[0]["prefix"][0][6] += 0.1
    if defect == "kind":
        fixed[0]["kind"] = "assisted"
    if defect == "method":
        del fixed[0]["results"]["direct"]
    if defect == "nan":
        fixed[0]["results"]["direct"]["native"]["state_4"] = float("nan")
    if defect == "status":
        fixed[0]["results"]["direct"]["ok"] = False
    with pytest.raises(ValueError):
        compare(original, fixed, tmp_path, Logger(tmp_path, "fixed"))
    assert not list(tmp_path.iterdir())


def test_fixture_is_marked_and_first_rejected_step_is_preserved(tmp_path):
    original = dict(_row(1, []), id="s4320-fixture", kind="fixture")
    fixed = deepcopy(original)
    fixed["results"]["lift"]["diagnostics"]["first_rejected_step"] = dict(
        s=0.0, end=0.25, reason="repair"
    )
    compare([original], [fixed], tmp_path, Logger(tmp_path, "fixed"))
    assert "Software check only" in (tmp_path / "report.md").read_text()
    row = _entry(tmp_path / "decisions.csv", method="lift", condition="fixed")
    assert row["first_rejection_reason"] == "repair"
    assert float(row["first_rejection_s"]) == 0.0
