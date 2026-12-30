"""Researcher-only local integration. Uses real BC, tiny refits and physical rollouts."""

import csv
import os
from pathlib import Path

import pytest

from experiments.pendulum_students import design, runner
from experiments.pendulum_students.__main__ import main
from rechunk.io import read_json, sha256


@pytest.mark.parametrize("diagnostic", [True, False])
def test_local_stages_and_restart(tmp_path, monkeypatch, diagnostic):
    source = Path(os.environ.get("SHIFT_BOUNDARY", "runs/boundary-full"))
    if not source.exists():
        pytest.skip("Set SHIFT_BOUNDARY to a completed full boundary study including bc/d3")
    original = design.settings

    def small(profile, diagnostic):
        cfg = original(profile, diagnostic)
        return dict(
            cfg, episodes=2, counts=[8], budgets=[1, 2] if diagnostic else [2], post_updates=2
        )

    monkeypatch.setattr(design, "settings", small)
    root = tmp_path / "study"
    stages = ["diagnose"] if diagnostic else ["single", "chunk"]
    flags = (
        []
        if diagnostic
        else ["--arms", "constrained", "--pools", "matched", "--prefixes", "1", "4"]
    )
    args = [
        *stages,
        "report",
        "--profile",
        "pilot",
        "--source",
        str(source),
        "--out",
        str(root),
        "--resume",
        "--no-figures",
        "--workers",
        "1",
        *flags,
    ]
    main(args)
    meta = read_json(root / "manifest.json")
    valid, ignored, inventory = runner.catalog(root, meta)
    assert not ignored and all(t["status"] == "verified" for t in inventory)
    assert sum(t["stage"] == "fit" for t in inventory) == (1 if diagnostic else 6)
    assert sum(t["stage"] == "eval" for t in inventory) == (3 if diagnostic else 9)
    report = root / (root / "LATEST").read_text().strip()
    if diagnostic:
        with (report / "diagnostics.csv").open() as f:
            diagnostics = list(csv.DictReader(f))
        assert len(diagnostics) == 3
        assert {t["policy"] for t in diagnostics} == {"historical", "n8-u1", "n8-u2"}
        starts = read_json(root / "data/bank.json")["starts"]
        keep = {s["start"]: s for s in starts if 500 - s["time"] >= 100}
        rows = read_json(root / "eval/historical-k1/outcomes.json")
        old = [r for r in rows if r["role"] == "boundary"]
        assert {r["source_start"] for r in old} == set(keep)
        assert all([r["theta"], r["omega"]] == keep[r["source_start"]]["query"] for r in old)
    else:
        with (report / "paired.csv").open() as f:
            pairs = list(csv.DictReader(f))
        assert any(p["contrast"] == "same_fit_K1" for p in pairs)
        assert all(int(p["episodes"]) == 2 and not p["hi_pp"] for p in pairs)
    before = {name: sha256(root / name / "DONE.json") for name in valid}
    before["report"] = sha256(report / "DONE.json")
    main(args)
    assert all(sha256(root / name / "DONE.json") == before[name] for name in valid)
    assert sha256(report / "DONE.json") == before["report"]
