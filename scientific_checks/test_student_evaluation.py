"""Run explicitly to verify independent scenarios and physical replay."""

from collections import Counter

import numpy as np
import pytest

from experiments.pendulum_students import evaluation as ev
from rechunk.io import read_json, write_json
from rechunk.recovery import pendulum as plant


@pytest.fixture
def prepared(tmp_path):
    data = plant.data(plant.DEFAULTS, 8, 0, 3321)
    p = tmp_path / "data"
    p.mkdir()
    np.savez(p / "d3.npz", **data)
    starts = [
        {
            "start": i,
            "time": t,
            "query": [0.1, 0.2],
            "episode": 0,
            "episode_id": int(data["train_ids"][0]),
            "redraws": 0,
            "radius": 1,
        }
        for i, t in enumerate((400, 401))
    ]
    write_json(
        p / "bank.json", {"tau": 0.11, "envelope": 9.0, "bank_id": "fixture", "starts": starts}
    )
    return p


def test_bank_matching_and_streams(prepared, tmp_path):
    generated = {}
    for split in ("diagnostic", "pilot", "test"):
        p = tmp_path / split
        ev.create_bank(prepared, p, split, 79, 2)
        design = read_json(p / "bank.json")
        cases = design["cases"]
        expected = Counter(clean=2, anchor=4, perturbed=16)
        if split == "diagnostic":
            expected.update(train=8, validation=2, probe=25, boundary=1)
        assert Counter(c["role"] for c in cases) == expected
        generated[split] = {(c["theta"], c["omega"]) for c in cases if c["role"] == "clean"}
        tracks = ev.paths(p, [c["case"] for c in cases])
        for c in cases:
            x, u = tracks[c["case"]]
            assert x.shape == (501 - c["time"], 2)
            assert u.shape == (500 - c["time"], 1)
            np.testing.assert_allclose(x[1:], plant.exact_step(x[:-1], u), atol=1e-13, rtol=0.0)
            np.testing.assert_array_equal(u, plant.expert(x[:-1]).astype(np.float32))
            if c["role"] in ("anchor", "perturbed"):
                start = next(
                    s for s in cases if s["role"] == "clean" and s["episode"] == c["episode"]
                )
                ref = tracks[start["case"]][0][c["time"]]
                dst = (x[0] - ref) / plant.STATE_SCALE
                assert np.linalg.norm(dst) == pytest.approx(c["radius"] * design["tau"], abs=1e-14)
                assert abs(x[0, 1]) <= design["envelope"]
        for c in cases:
            if c["role"] == "anchor":
                offsets = [
                    p
                    for p in cases
                    if p["role"] == "perturbed"
                    and p["episode"] == c["episode"]
                    and p["time"] == c["time"]
                ]
                assert len({p["direction_rad"] for p in offsets}) == 1
    assert len(set.union(*generated.values())) == 6
    ev.create_bank(prepared, tmp_path / "repeat", "test", 79, 2)
    assert read_json(tmp_path / "repeat/bank.json") == read_json(tmp_path / "test/bank.json")


def test_diagnostics_and_expert_identity(prepared, tmp_path):
    def expert(x):
        return plant.expert(x).astype(np.float32)

    b, out = tmp_path / "bank", tmp_path / "eval"
    ev.create_bank(prepared, b, "diagnostic", 15, 1)
    rows = ev.evaluate(b, out, expert, 1, 1)
    assert all(r["gain_vs_expert"] == 0 and r["hold"] == r["expert_hold"] for r in rows)
    d = ev.diagnostics(prepared, b, out, expert, 4)
    assert d["train_rmse"] == 0 and d["val_rmse"] == 0 and d["clean_rmse"] == 0
    assert d["clean_expert_rmse"] == 0
    assert d["gain_angle"] == pytest.approx(-20.11, abs=1e-4)
    assert d["gain_omega"] == pytest.approx(-7.08, abs=1e-4)
    assert d["linearization_valid"] and d["spectral_radius"] < 1
    with np.load(out / "error-rows.npz", allow_pickle=False) as records:
        assert len(records["x"]) == 499 * 10 + 500 + sum(r["steps"] for r in rows)
        np.testing.assert_array_equal(records["expert"], records["applied"])


def test_chunk_replans_with_no_teacher(prepared, tmp_path, monkeypatch):
    b, out = tmp_path / "bank", tmp_path / "eval"
    ev.create_bank(prepared, b, "pilot", 123, 1)

    def forbid(*args):
        pytest.fail("Teacher was called during student rollout")

    monkeypatch.setattr(plant, "expert", forbid)

    def chunk(x):
        return np.sin(x[:, 0:1] + np.arange(16)[None, :])

    rows = ev.evaluate(b, out, chunk, 16, 4)
    tracks = ev.paths(out, [r["case"] for r in rows])
    for r in rows:
        x, u = tracks[r["case"]]
        assert len(u) == r["steps"] and r["queries"] == (len(u) + 3) // 4
        expected = chunk(x[:-1:4])[:, :4].ravel()[: len(u)]
        np.testing.assert_array_equal(u[:, 0], expected)
        np.testing.assert_allclose(plant.exact_step(x[:-1], u), x[1:], atol=1e-13, rtol=0.0)
