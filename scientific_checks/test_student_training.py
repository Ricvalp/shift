"""Researcher-run CPU fits on synthetic data. Never in default test discovery."""

import math

import numpy as np
import pytest
import torch

from experiments.pendulum_students import training as fit
from rechunk.io import read_json, sha256
from rechunk.recovery import pendulum as plant


@pytest.fixture
def archive(tmp_path):
    torch.set_num_threads(1)
    source = tmp_path / "source"
    source.mkdir()
    rng = np.random.default_rng(349)
    x = rng.normal(size=(10, 8, 2))
    u = rng.uniform(-3, 3, size=(10, 7, 1)).astype(np.float32).astype(np.float64)
    data = {
        "x": x[:8],
        "u": u[:8],
        "val_x": x[8:],
        "val_u": u[8:],
        "x_next": x[:8, 1:],
        "train_ids": np.arange(8),
        "val_ids": np.arange(8, 10),
        "valid_continuation": np.ones((8, 7), dtype=bool),
    }
    np.savez(source / "d3.npz", **data)
    return source, data


def _args(**changes):
    defaults = {
        "H": 1,
        "count": 8,
        "seed": 133,
        "updates": 12,
        "batch": 10,
        "width": 8,
        "lr": 1e-3,
        "parent": None,
        "added": None,
        "log": None,
    }
    return dict(defaults, **changes)


def _checkpoint(folder):
    return torch.load(folder / "model.pt", map_location="cpu", weights_only=True)


def _same_weights(path1, path2):
    weights1, weights2 = (_checkpoint(p)["weights"] for p in (path1, path2))
    assert weights1.keys() == weights2.keys()
    for k in weights1:
        torch.testing.assert_close(weights1[k], weights2[k], rtol=0, atol=0)


def test_single_action_exact_legacy_fit_and_frozen_predictor(tmp_path, archive):
    source, data = archive
    legacy, new = tmp_path / "legacy", tmp_path / "base"
    cfg = dict(plant.DEFAULTS, frames=8, bc_width=8, batch=10, bc_epochs=2)
    old = plant.fit(cfg, data, "bc", 133, "cpu", legacy, None)
    total = cfg["bc_epochs"] * math.ceil(8 * 7 / cfg["batch"])
    fit.train(source, new, **_args(updates=total))
    _same_weights(legacy, new)
    query = data["val_x"].reshape(-1, 2)
    for path in (legacy, new):
        raw = fit.load(path, 1, width=8)(query)
        np.testing.assert_array_equal(old(query), np.clip(raw, -3, 3))
    assert read_json(new / "fit.json")["final"]["examples"] == 2 * 8 * 7


def test_frozen_chunk_normalization_and_paired_sampling(tmp_path, archive):
    source, data = archive
    base = tmp_path / "base"
    fit.train(source, base, **_args(H=3))
    checksum = sha256(base / "model.pt")
    weights = _checkpoint(base)["weights"]
    x, y = fit.windows(data["x"], data["u"], 3)
    assert weights["y_scale"].shape == (1,)
    assert weights["y_shift"].item() == pytest.approx(y.mean(), abs=1e-6)
    assert weights["y_scale"].item() == pytest.approx(np.abs(y - y.mean()).mean(), abs=1e-6)
    # Validation-only changes cannot influence the selected model.
    alt = tmp_path / "alt"
    alt.mkdir()
    np.savez(alt / "d3.npz", **dict(data, val_x=data["val_x"] + 25.0, val_u=-data["val_u"]))
    fit.train(alt, tmp_path / "altbase", **_args(H=3))
    _same_weights(base, tmp_path / "altbase")

    arms = {
        "a": (x[:19], y[:19]),
        "b": (x[:19], -y[:19]),
        "smaller": (x[:6], y[:6]),
        "continued": None,
        "fallback": (x[:0], y[:0]),
    }
    fits = {}
    for key, extra in arms.items():
        dest = tmp_path / key
        fit.train(source, dest, **_args(H=3, parent=base, added=extra))
        ck = _checkpoint(dest)
        for k in ["x_shift", "x_scale", "y_shift", "y_scale"]:
            torch.testing.assert_close(ck["weights"][k], weights[k], rtol=0, atol=0)
        fits[key] = info = read_json(dest / "fit.json")
        assert info["parent_sha256"] == checksum
        assert info["final"]["examples"] == 120
        assert info["final"]["added_examples"] == (60 if info["n_added"] else 0)
        assert info["fallback"] == (key == "fallback")
        assert fit.load(dest, 3, width=8)(x[:5]).shape == (5, 3)

    assert len({f["draw_hashes"][0] for f in fits.values()}) == 1
    assert fits["a"]["draw_hashes"] == fits["b"]["draw_hashes"]
    _same_weights(tmp_path / "continued", tmp_path / "fallback")
    assert checksum == sha256(base / "model.pt")
    with pytest.raises(ValueError, match="archive or episode count"):
        fit.train(source, tmp_path / "invalid", **_args(H=3, parent=base, count=4))
    with pytest.raises(ValueError, match="demonstration-only"):
        fit.train(source, tmp_path / "invalid2", **_args(H=3, parent=tmp_path / "a"))


@pytest.mark.parametrize("post", [False, True])
def test_training_resume_preserves_random_streams_and_snapshot(tmp_path, archive, post):
    source, data = archive
    parent, added = None, None
    if post:
        parent = tmp_path / "base"
        fit.train(source, parent, **_args())
        added = fit.windows(data["x"], data["u"], 1)
    kwargs = _args(parent=parent, added=added, snapshots=(3, 8))
    whole, resumed = tmp_path / "whole", tmp_path / "resumed"
    fit.train(source, whole, **kwargs)

    def stop(step, metrics):
        if step == 3:
            raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        fit.train(source, resumed, **dict(kwargs, log=stop))
    assert _checkpoint(resumed / "step-3")["updates"] == 3
    with pytest.raises(ValueError, match="changed on resume"):
        fit.train(source, resumed, **dict(kwargs, lr=2e-3))
    calls = []
    fit.train(source, resumed, **dict(kwargs, log=lambda step, row: calls.append(step)))
    assert calls == [8, 12]
    for child in ("", "step-3", "step-8"):
        _same_weights(whole / child, resumed / child)
    assert (whole / "learning.csv").read_bytes() == (resumed / "learning.csv").read_bytes()
    assert (
        read_json(whole / "fit.json")["draw_hashes"]
        == read_json(resumed / "fit.json")["draw_hashes"]
    )


def test_load_returns_raw_predictions_and_rejects_bad_metadata(tmp_path):
    net = fit._build(3, 5, 23)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.layers[-1].bias.copy_(torch.tensor([-5.0, 0.0, 5.0]))
    torch.save({"kind": "chunk_bc", "H": 3, "weights": net.state_dict()}, tmp_path / "model.pt")
    raw = fit.load(tmp_path, 3, width=5)
    np.testing.assert_array_equal(raw([[0.0, 0.0]]), [[-5.0, 0.0, 5.0]])
    with pytest.raises(ValueError, match="horizon"):
        fit.load(tmp_path, 1, width=5)
    with pytest.raises(ValueError, match="finite"):
        raw([[np.inf, 0.0]])
