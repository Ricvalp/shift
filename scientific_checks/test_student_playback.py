"""Researcher-run playback and figure export on tiny invented saved archives."""

import csv

import numpy as np
import pytest

from experiments.pendulum_students import analysis, visuals
from rechunk.io import write_json
from rechunk.recovery.telemetry import Logger


@pytest.mark.parametrize("diagnostic", [False, True])
def test_report_media_are_synchronized_with_the_saved_branch(tmp_path, diagnostic):
    out = tmp_path / "report"
    out.mkdir()
    roles = ["clean", "perturbed"] + (["probe"] if diagnostic else [])
    split = "diagnostic" if diagnostic else "pilot"
    cases = [
        {
            "case": i,
            "episode": 0,
            "role": role,
            "time": 100 if i == 1 else 0,
            "radius": 4 if i == 1 else 0,
            "theta": float(i),
            "omega": 0.0,
            "steps": 2,
            "dtheta": 0.08 if role == "probe" else 0.0,
            "domega": 0.4 if role == "probe" else 0.0,
        }
        for i, role in enumerate(roles)
    ]
    bank = {
        "split": split,
        "cases": cases,
        "radii": [0.5, 1, 2, 4],
        "anchors": [100, 350],
        "dt": 0.02,
    }
    task = {
        "name": "eval/test",
        "H": 1,
        "K": 1,
        "B": 0 if diagnostic else 64,
        "arm": "historical" if diagnostic else "lift",
        "pool": "control" if diagnostic else "matched",
        "seed": 3321,
        "count": 8,
        "updates": 800 if diagnostic else 400,
        "model": "fit/test",
    }
    paths = []
    for sign, folder in [(1, "bank"), (-1, task["name"])]:
        path = tmp_path / folder
        path.mkdir(parents=True)
        x = np.array(
            [[[i, 0], [i + sign * 0.1, 1], [i + sign * 0.2, 1]] for i in range(len(roles))]
        )
        paths.append(x)
        np.savez(
            path / "paths.npz",
            x=x.reshape(-1, 2),
            offsets=np.arange(len(roles) + 1) * 2,
            u=np.zeros((len(roles) * 2, 1)),
        )
    if diagnostic:
        write_json(
            tmp_path / task["name"] / "diagnostics.json",
            {k + "_rmse": 0.42 for k in ("train", "val", "clean_expert", "clean", "perturbed")},
        )
    else:
        write_json(tmp_path / task["model"] / "fit.json", {"fallback": True})
    summary = [
        {
            "policy": analysis.name(task),
            "scope": scope,
            "occupancy": 0.2,
            "hold": 0.0,
            "complete": diagnostic,
            "fallbacks": int(not diagnostic),
        }
        for scope in ["anchor", "radius-0.5", "radius-1", "radius-2", "radius-4"]
    ]
    visuals.draw(
        tmp_path, out, {"split": split}, bank, [task], summary, Logger(out, "pendulum"), False
    )
    with (out / "displays.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(roles)
    gallery = (out / "motion.html").read_text()
    for i, row in enumerate(rows):
        assert row["clip"] in gallery
        assert int(row["case"]) == i and row["role"] == roles[i]
        assert ("fallback" in row["panel"]) == (not diagnostic)
        media = out / "motion" / row["clip"]
        assert media.with_suffix(".gif").read_bytes().startswith(b"GIF")
        assert media.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
        with np.load(media.with_suffix(".npz"), allow_pickle=False) as archive:
            assert archive["labels"].tolist() == ["Expert", row["panel"]]
            np.testing.assert_array_equal(archive["states"], [x[i] for x in paths])
    assert len(list(out.glob("*.pdf"))) == len(list(out.glob("*.png"))) == 1 + diagnostic
