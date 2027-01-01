"""Synthetic software fixtures. No training, solver, rollout or tracker calls."""

import csv
import sys

import numpy as np
import pytest

from experiments.pushing_horizons import stage2 as s
from rechunk.__main__ import parser
from rechunk.artifacts import transaction
from rechunk.io import digest, read_json, write_csv, write_json
from rechunk.recovery import cli, pushing


def test_native_command_has_one_override(tmp_path, monkeypatch):
    dest = tmp_path / "study"
    cmd = s.command(dest, 3325, "offline", True)
    assert cmd[:5] == [sys.executable, "-B", "-u", "-m", "rechunk"]
    a = parser().parse_args(cmd[5:])
    assert a.out == dest / "seed-3325" and a.seed == 3325
    assert a.resume and a.shooting and a.wandb == "offline" and a.workers == 1
    assert a.profile == "full" and a.device == "cpu" and a.reuse_from is None
    assert a.only is None and a.index is None
    resolved = cli.resolve(a, pushing)
    a.config = None
    assert resolved == dict(cli.resolve(a, pushing), K=8)
    assert resolved["B"] == 8 and resolved["H"] == 16
    assert "--resume" not in s.command(dest, 3322, "disabled", False)
    assert not dest.exists()
    monkeypatch.setattr(s, "CONFIG", tmp_path / "k8.json")
    write_json(s.CONFIG, {"K": 8, "B": 4})
    with pytest.raises(ValueError, match="only K"):
        s.command(dest, 3325, "offline", True)


def _banks(k):
    prefix = [[0.0, 0.0]] * k
    proposals = [
        {"condition": c, "id": i, "draw": 0, "time": 0, "prefix": prefix, "requested": prefix}
        for i, c in enumerate(("natural", "assisted"))
    ]
    state = [0.0] * 8
    common = {"phase": "contact", "draw": 0, "prefix": prefix, "state": state}
    groups = [
        [
            "nominal",
            0,
            [{"type": "nominal", "draw": 0, "phase": "reset", "prefix": [], "state": state}],
        ],
        [
            "contact",
            k,
            [dict(type="controlled", dx=0, dy=0, **common), dict(type="natural", **common)],
        ],
    ]
    return proposals, groups


def _fixture(root, k, *, drift=False):
    cfg = {
        "K": k,
        "B": 8,
        "H": 16,
        "phases": {"contact": 0},
        "offsets": [0],
        "repeats": 1,
        "draws": 1,
        "train_times": [0],
        "kinds": ["standard", "multistep"],
        "data_seed": 3321,
        "restarts": 8,
        "lm_steps": 50,
    }
    meta = {
        "cfg": cfg,
        "cells": dict(cli.cells("pushing", cfg)),
        "experiment": "pushing",
        "profile": "full",
        "seed": 3321,
        "device": "cpu",
    }
    if k == 4:
        meta["reuse"] = {"manifest": "original-source"}
    write_json(root / "manifest.json", meta)
    write_json(root / "progress.json", {"completed": list(s.CELLS), "pending": []})
    proposals, groups = _banks(k)
    if drift:
        proposals[0]["prefix"][0][0] = 0.1
    goal = np.zeros(3)
    parents = {}
    for cell in ("base", *s.CELLS):
        info = dict(meta, group=f"pushing-full-{digest(meta)[:10]}", cell=cell)
        path = root / cell
        if cell != "base":
            parents = {"base": read_json(root / "base/DONE.json")["checksum"]}
        with transaction(path, digest([info, parents]), info, parents, False):
            write_json(path / "proposals.json", proposals)
            write_json(path / "handoffs.json", groups)
            (path / "learning.csv").write_text("identical training history")
            if cell == "base":
                (path / "policy.pt").write_bytes(b"identical checkpoint")
                np.savez(path / "data.npz", x=np.zeros((1, 17, 8)), goal=goal)
                continue
            write_json(path / "validation.json", {"identity": cell})
            policies = []
            for name in s.POLICIES:
                ids = [] if name in ("Base", "Continued BC") else [0]
                directory = path
                if name != "Base":
                    directory = path / "students" / s.slug(name)
                    write_json(
                        directory / "cohort.json", {"policy": name, "ids": ids, "fallback": False}
                    )
                    (directory / "policy.pt").write_bytes(b"fixed")
                miss = name in ("Shooting", "Matched shooting")
                row = {"policy": name, "distinct_labels": len(ids), "fallback": False}
                for split in s.SPLITS:
                    row[split + "_trials"] = 1
                    row[split + "_success"] = 1.0
                    row[split + "_final_success"] = float(not miss)
                    row[split + "_min_goal_error"] = 0.0
                policies.append(row)
                for i, (_, q, group) in enumerate(groups):
                    states = np.zeros((len(group), 17 - q, 8))
                    if miss:
                        states[:, -1, 2] = 0.05
                    np.savez(directory / f"eval-{i}.npz", x=states, goal=goal)
            write_csv(path / "policy.csv", policies)
            write_csv(
                path / "policy-comparison.csv",
                [
                    {
                        "type": t,
                        "pool": p,
                        "trials": 1,
                        "available": True,
                        "delta_success": 0,
                        "delta_final_success": 1,
                    }
                    for t in s.SPLITS
                    for p in ("all", "matched")
                ],
            )


def test_verified_full_stage_and_repeat_report(tmp_path):
    base = tmp_path / "previous"
    _fixture(base, 4)
    _fixture(tmp_path / "seed-3321", 8)
    s.validate(tmp_path, 3321, base)
    s.report(tmp_path, [3321])
    out = tmp_path / "report"
    with (out / "policies.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 12 * 3 * 3
    with (out / "paired-tracking.csv").open() as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if r["left"] == "Matched PATCH" and r["type"] == "controlled"
        )
        assert row["delta_final_success"] == "1.0"
        assert float(row["delta_position_error_m_8"]) == pytest.approx(-0.05)
        assert row["sd_delta_position_error_m_8"] == ""
    s.report(tmp_path, [3321])
    (out / "report.md").write_text("independent content")
    with pytest.raises(FileExistsError):
        s.report(tmp_path, [3321])


def test_changed_prefix_rejected_after_receipt_checks(tmp_path):
    _fixture(tmp_path / "prior", 4)
    _fixture(tmp_path / "seed-3321", 8, drift=True)
    with pytest.raises(ValueError, match="original prefix"):
        s.validate(tmp_path, 3321, tmp_path / "prior")


def test_wrong_stage_and_fallback_aggregation(tmp_path):
    _fixture(tmp_path / "seed-3321", 4)
    with pytest.raises(ValueError, match="K=8"):
        s.report(tmp_path, [3321])
    assert not (tmp_path / "report").exists()
    rows = [
        {"seed": 1, "available": False, "metric": 0.1},
        {"seed": 2, "available": True, "metric": 0.9},
    ]
    (result,) = s._means(rows, (), ("metric",))
    assert result == {"n": 1, "missing_seeds": [1], "metric": 0.9, "sd_metric": None}
