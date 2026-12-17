"""Invented summary rows and inert filenames. No SDK, figures or experiment code."""

from types import SimpleNamespace

import pytest

from rechunk.io import write_json
from rechunk.study.report_tracking import log_report


def _log(out, *, through, figures=False):
    payload = {}
    sdk = SimpleNamespace(
        Table=lambda columns, data: [dict(zip(columns, row, strict=True)) for row in data],
        Image=lambda path, caption: (path, caption),
    )
    log_report(SimpleNamespace(log=payload.update), sdk, out, through=through, figures=figures)
    return payload


def _diagnostics(out, through):
    row = {
        "condition": "natural",
        "method": "lift",
        "acceptance": 0.0,
        "attempts": 2,
        "accepted": 0,
    }
    direct = dict(row, method="direct", acceptance=1.0, accepted=2)
    write_json(
        out / "diagnostics.json",
        {
            "through": through,
            "warnings": ["fixture"],
            "shared_anchor_calls": 1,
            "shared_anchor_seconds": 2.5,
            "acceptance": [row, direct],
            "drift": [dict(row, collapsed_sources=1)],
            "rejection_reasons": [dict(row, reason="fixture", primary=2)],
            "physical": [
                dict(row, horizon=4, mean_delta=0.0, unmeasured_accepted=0),
                dict(direct, horizon=4, mean_delta=None, unmeasured_accepted=2),
            ],
            "paired": [{"subset": "both_accepted", "included": 0, "available": 0}],
        },
    )


@pytest.mark.parametrize("stage", ["physical", "labels"])
def test_screen_summary_keeps_zero_yield_and_missing_values_separate(tmp_path, stage):
    _diagnostics(tmp_path, stage)
    logged = _log(tmp_path, through=stage)
    assert logged["acceptance/natural_lift"] == 0
    assert logged["physical_mean_delta/natural_lift_k4"] == 0
    assert logged["tables/physical_screen"][1]["mean_delta"] is None
    assert logged["tables/physical_lift_minus_direct"][0]["included"] == 0
    assert logged["teacher/warning_count"] == 1
    assert logged["tables/proposal_drift"][0]["collapsed_sources"] == 1
    assert logged["tables/teacher_reasons"][0]["primary"] == 2
    assert "physical_mean_delta/natural_direct_k4" not in logged
    assert "tables/recovery" not in logged
    with pytest.raises(ValueError, match="stage mismatch"):
        _log(tmp_path, through="eval")


def test_saved_comparisons_and_only_allowlisted_media(tmp_path):
    _diagnostics(tmp_path, "eval")
    score = {
        "kind": "controlled",
        "arm": "natural.count.lift",
        "recovery": 0,
        "available_all_refs": True,
        "any_fallback": True,
    }
    pair = {
        "kind": "controlled",
        "arm": "natural.paired.lift",
        "control": "natural.paired.direct",
        "difference": None,
        "contrast_available": False,
        "fallback_included": True,
    }
    valid = dict(
        pair,
        arm="assisted.attempt.lift",
        control="assisted.attempt.direct",
        difference=-0.25,
        contrast_available=True,
        fallback_included=False,
        low95=-0.4,
    )
    write_json(tmp_path / "recovery.json", {"scores": [score], "paired": [pair, valid]})
    names = ["physical-check", "private"] + [
        f"{c}-{mode}{suffix}"
        for c in ("natural", "assisted")
        for mode in ("attempt", "paired", "count")
        for suffix in ("", "-magnitude")
    ]
    for name in names:
        (tmp_path / f"ReCHUNK-{name}.png").touch()
        (tmp_path / f"ReCHUNK-{name}.caption.txt").write_text(f"{name}\n")
    logged = _log(tmp_path, through="eval", figures=True)
    assert logged["recovery_controlled/natural_count_lift_includes_bc_fallback"] == 0
    assert logged["lift_minus_direct_controlled/assisted_attempt"] == -0.25
    assert not any("natural_paired" in k for k in logged)
    unavailable, available = logged["tables/recovery_contrasts"]
    assert unavailable["difference"] is None and not unavailable["contrast_available"]
    assert available["low95"] == -0.4
    assert [v[1] for k, v in logged.items() if k.startswith("figures/")] == [
        name for name in names if name != "private"
    ]
    path = tmp_path / "ReCHUNK-physical-check.png"
    path.unlink()
    path.symlink_to(tmp_path / "ReCHUNK-private.png")
    with pytest.raises(ValueError, match="regular report file"):
        _log(tmp_path, through="eval", figures=True)
