"""Synthetic metrics, manifests and receipts. No policy loading or simulation."""

import csv

import numpy as np
import pytest

from experiments.pushing_horizons import design, frozen, report
from experiments.pushing_horizons.metrics import METRICS
from rechunk.artifacts import transaction
from rechunk.io import write_csv, write_json, write_text


def _plan(*seeds):
    return {
        "seeds": list(seeds),
        "horizons": [4, 8, 2],
        "source_cfg": {"phases": {"contact": 0}, "offsets": [0], "repeats": 2},
        "sources": {
            str(s): {"manifest": f"source{s}", "checksums": {"base": str(s)}} for s in seeds
        },
        "code": "code",
        "dependencies": {},
    }


def _rows(fit, k):
    # One additional final success for PATCH at K=8, only for the first fit.
    result = {}
    for policy in design.POLICIES:
        win = policy == "ReCHUNK" and k == 8 and fit == 1
        scores = {m: np.full(6, fit / 1000) for m in METRICS}
        scores["success"] = scores["final_success"] = np.array([win, False] * 3)
        result[policy] = scores
    return result


def _seed(root, plan, fit, k, mutate=None):
    out = root / f"k{k}/seed-{fit}"
    ident, info, parents = design.identity(plan, fit, k)
    index = [{"type": split} for split in design.SPLITS for _ in range(2)]
    policies, pairs = [], []
    for cell in design.CELLS:
        a, b = frozen.summaries(fit, cell, k, index, _rows(fit, k), _rows(fit, 4))
        policies.extend(a)
        pairs.extend(b)
    if mutate:
        mutate(policies, pairs, parents)
    with transaction(out, ident, info, parents, False):
        write_csv(out / "policies.csv", policies)
        write_csv(out / "comparisons.csv", pairs)
        write_text(out / "motion.html", "gallery")
        write_json(out / "tracking.json", {"mode": "disabled"})
    return out


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_summary_barriers_and_paired_uncertainty(tmp_path):
    plan = _plan(1, 2)
    for k in plan["horizons"]:
        for fit in plan["seeds"]:
            _seed(tmp_path, plan, fit, k)
        report.collect(tmp_path, plan, k)
        d = tmp_path / f"k{k}/report"
        scores, pairs = _read(d / "summary.csv"), _read(d / "paired.csv")
        assert len(scores) == 72 and len(pairs) == (63 if k == 4 else 135)
        if k == 8:
            row = next(r for r in scores if r["policy"] == "ReCHUNK")
            assert float(row["mean_final_success"]) == 0.25
            assert float(row["mean_position_error_m_mean"]) == pytest.approx(0.0015)
            for other in ("ReCHUNK", "Shooting"):
                p = next(r for r in pairs if r["left"] == "ReCHUNK" and r["right"] == other)
                assert int(p["right_k"]) == (4 if other == "ReCHUNK" else 8)
                assert float(p["mean_delta_final_success"]) == 0.25
                assert float(p["sd_delta_final_success"]) == pytest.approx(0.125**0.5)
                assert p["wins_success"] == "1" and p["losses_success"] == "0"
            text = (d / "report.md").read_text()
            assert "Δ final vs K=4" in text and "+25.00 ± 35.36" in text
            assert "Matched PATCH" in text and "../seed-2/motion.html" in text


def test_partial_or_tampered_seeds_never_published(tmp_path):
    plan = _plan(1, 2)
    seed = _seed(tmp_path, plan, 1, 4)
    with pytest.raises(FileNotFoundError):
        report.collect(tmp_path, plan, 4)
    _seed(tmp_path, plan, 2, 4)
    write_text(seed / "policies.csv", "changed")
    with pytest.raises(ValueError, match="Corrupt"):
        report.collect(tmp_path, plan, 4)
    assert not (tmp_path / "k4/report").exists()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p, c, parents: parents.update(base="different"),
        lambda p, c, parents: p.append(p[0]),
        lambda p, c, parents: c.pop(),
        lambda p, c, parents: p[0].update(seed=5),
        lambda p, c, parents: c[0].update(trials=1),
        lambda p, c, parents: p[0].update(state_error_4=np.nan),
        lambda p, c, parents: c[0].update(delta_position_error_m_8=1),
        lambda p, c, parents: c[0].update(wins_success=1, losses_success=1),
    ],
)
def test_reject_inconsistent_receipted_rows(tmp_path, mutate):
    plan = _plan(1)
    _seed(tmp_path, plan, 1, 4, mutate)
    with pytest.raises(ValueError):
        report.collect(tmp_path, plan, 4)
    assert not (tmp_path / "k4/report").exists()


def test_one_seed_sd_undefined_and_cross_horizon_requires_verified_reference(tmp_path):
    plan = _plan(1)
    path = _seed(tmp_path, plan, 1, 4)
    report.collect(tmp_path, plan, 4)
    assert _read(tmp_path / "k4/report/paired.csv")[0]["sd_delta_success"] == ""
    _seed(tmp_path, plan, 1, 8)
    write_text(path / "policies.csv", "changed")
    with pytest.raises(ValueError, match="Corrupt"):
        report.collect(tmp_path, plan, 8)


def test_gap_changes_are_paired_within_fit(tmp_path):
    from experiments.pushing_horizons.compare import compare

    plan = dict(_plan(1, 2), stage="stage1")
    write_json(tmp_path / "manifest.json", plan)
    for k in (4, 8):
        for fit in plan["seeds"]:
            _seed(tmp_path, plan, fit, k)
    result = compare(tmp_path, through=8)
    rows = _read(result.with_suffix(".csv"))
    item = next(r for r in rows if r["left"] == "ReCHUNK" and r["right"] == "Shooting")
    assert float(item["success"]) == 0.25
    assert float(item["sd_success"]) == pytest.approx(0.125**0.5)
    assert "25.00 ± 35.36" in result.read_text()
    with pytest.raises(FileNotFoundError):
        compare(tmp_path)
    assert not (tmp_path / "comparison.md").exists()
