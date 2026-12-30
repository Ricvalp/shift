"""Researcher-run integration and reproduction checks. Requires explicit pytest path."""

import os
from pathlib import Path

import numpy as np
import pytest

from experiments.boundary import design, evaluate, history, store
from experiments.boundary.__main__ import main, parse
from rechunk.io import digest, read_json
from rechunk.recovery import pendulum as plant
from rechunk.recovery import swing


def test_recollection_caps_and_feedback():
    cfg = design.default_cfg(3321)
    original = plant.data(cfg, 8, 0, 3321)
    reserved = design.conservative(original)
    x, u = design.collect(original["x"][:, 0], 499, 3)
    np.testing.assert_array_equal(x, original["x"])
    np.testing.assert_array_equal(u, original["u"])
    np.testing.assert_array_equal(x[:, 0], reserved["x"][:, 0])
    np.testing.assert_array_equal(original["val_x"][:, 0], reserved["val_x"][:, 0])
    expected = np.clip(plant.expert(reserved["x"][:, :-1]), -2.5, 2.5).astype(np.float32)
    np.testing.assert_array_equal(expected, reserved["u"])
    assert not np.array_equal(expected, np.clip(u, -2.5, 2.5))
    np.testing.assert_array_equal(
        plant.exact_step(reserved["x"][:, :-1], reserved["u"]), reserved["x_next"]
    )
    _, noisy = design.collect(x[:, 0], 12, 2.5, noise=0.1)
    assert np.max(abs(noisy)) <= 2.5
    bank = swing.cases(original, cfg)
    design.check_master(original, bank)
    for s in bank["starts"]:
        a = design.shifted(s, original, original, bank["envelope"])
        b = design.shifted(s, original, reserved, bank["envelope"])
        np.testing.assert_array_equal(a["offset"], b["offset"])
        np.testing.assert_allclose(
            np.asarray(b["query"]) - reserved["x"][s["episode"], s["time"]],
            np.asarray(a["offset"]) * plant.STATE_SCALE,
            atol=2e-14,
        )


def test_solver_model_error_and_target_protocol(tmp_path):
    meta = design.manifest(parse(["--out", str(tmp_path), "mismatch"]))
    x, u = design.collect([[0.51, 0.1]], 12, 3)
    bank = dict(tau=0.01, epsilon=0.001, envelope=15.0)
    s = dict(
        episode=0,
        episode_id=1,
        start=0,
        time=0,
        anchor=0,
        radius=0.5,
        direction=0,
        redraws=0,
        phase="swing",
        eligible=True,
        query=[0.515, 0.1],
    )
    targets = []
    for arm in ("recorded", "replay"):
        spec = design.Cell(3, 3, 3, 0.05, arm)
        window, row = list(
            evaluate.teacher(meta, bank, spec, dict(x=x, u=u), [s], [8], "mismatch", ["unchanged"])
        )
        targets.append(window["target"])
        assert row["identity_error"] < 1e-12
        if arm == "recorded":
            np.testing.assert_allclose(
                row["physical_residual"], row["model_residual"] + row["D_err"], atol=2e-14
            )
        else:
            np.testing.assert_allclose(
                row["physical_residual"],
                row["model_residual"] + row["D_err"] - row["D_err_expert"],
                atol=2e-14,
            )
    assert np.linalg.norm(targets[0] - targets[1]) > 1e-6


def test_single_start_worker_resume_and_report(tmp_path):
    args = [
        "--out",
        str(tmp_path),
        "--reconstruct",
        "--resume",
        "--start",
        "0",
        "--cells",
        "d3c3s3",
        "--no-figures",
    ]
    main(["directions", "limits", "methods", "report", *args])
    meta = read_json(tmp_path / "manifest.json")
    before = store.ready(tmp_path, meta, "methods/d3c3s3/a00")[1]
    main(["methods", *args])
    assert before == store.ready(tmp_path, meta, "methods/d3c3s3/a00")[1]
    records = list(store.records(tmp_path / "limits/d3c3s3/a00"))
    assert {r["horizon"] for r in records} == set(meta["horizons"])
    for r in records:
        if r["kind"] == "proposal" and "actions" in r:
            assert np.max(np.abs(r["actions"])) <= 3
    report = tmp_path / (tmp_path / "LATEST").read_text().strip()
    assert (report / "coverage.csv").is_file() and (report / "paired.csv").is_file()


def test_historical_pair_reproduction(tmp_path):
    source = Path(os.environ.get("SHIFT_MASTER", "runs/pendulum-full"))
    comparison = Path(os.environ.get("SHIFT_RELAXED", "runs/pendulum-torque4"))
    if not source.exists() or not comparison.exists():
        pytest.skip("Set SHIFT_MASTER and SHIFT_RELAXED for the historical check")
    report, studies = history.snapshot(source, comparison)
    assert not report["ignored"], report["ignored"]
    assert report["paired"]["same_bank"] and report["paired"]["same_policy"]
    assert all(report["paired"]["array_equality"].values())
    meta = design.manifest(
        parse(["prepare", "--profile", "full", "--out", str(tmp_path), "--source", str(source)])
    )
    design.prepare(meta, tmp_path)
    bank = read_json(tmp_path / "bank.json")
    data = history.load_arrays(tmp_path / "d3.npz")
    for cap, study in zip((3, 4), studies, strict=True):
        starts = [
            design.shifted(bank["starts"][8 * a], data, data, bank["envelope"])
            for a in bank["focus"][:2]
        ]
        for s in starts:
            for r in evaluate.teacher(
                meta, bank, design.Cell(3, cap, 3), data, [s], meta["horizons"], "limits", ["lift"]
            ):
                if r["kind"] == "proposal":
                    old = study[3][history.key(s), r["horizon"], "lift"]
                    assert old["reason"] == r["reason"]
                    assert old["actions"] == digest(r.get("actions"))
                    assert old["recovered"] == bool(r["model_valid"] and r["valid"])
