"""Pure indexing, pairing and bookkeeping checks on invented arrays."""

import numpy as np
import pytest

from experiments.pendulum_students import training as fit


def _invented():
    states = np.arange(30).reshape(3, 5, 2)
    commands = np.array([[-3, -2, -1, 0], [3, 2, 1, 0], [1, -1, 1, -1]])[..., None]
    return {
        "x": states[:2],
        "u": commands[:2],
        "val_x": states[2:],
        "val_u": commands[2:],
        "valid_continuation": np.ones((2, 4), dtype=bool),
        "train_ids": [2, 9],
        "val_ids": [7],
    }


@pytest.mark.parametrize("H", [1, 2, 3, 4])
def test_half_open_chunk_windows(H):
    d = _invented()
    x, y = fit.windows(d["x"], d["u"], H)
    assert x.shape == (2 * (5 - H), 2)
    assert y.shape == (len(x), H)
    for i, (state, target) in enumerate(zip(x, y, strict=True)):
        ep, step = divmod(i, 5 - H)
        np.testing.assert_array_equal(state, d["x"][ep, step])
        np.testing.assert_array_equal(target, d["u"][ep, step : step + H, 0])
    x[:] = 0
    assert d["x"].any()


@pytest.mark.parametrize("H", [True, -1, 0, 5, 2.0])
def test_invalid_window(H):
    d = _invented()
    with pytest.raises(ValueError):
        fit.windows(d["x"], d["u"], H)


def test_archive_uses_nested_episodes_and_disjoint_validation(tmp_path):
    p = tmp_path / "fake.npz"
    d = _invented()
    np.savez(p, **d)
    first, val, ids, held = fit._data(p, 2, 1)
    both = fit._data(p, 2, 2)[0]
    assert ids == [2] and held == [7]
    assert len(first[0]) == len(val[0]) == 3
    for shorter, longer in zip(first, both, strict=True):
        np.testing.assert_array_equal(shorter, longer[:3])
    with pytest.raises(ValueError, match="episode count"):
        fit._data(p, 2, 3)
    np.savez(p, **dict(d, val_ids=[9]))
    with pytest.raises(ValueError, match="validation"):
        fit._data(p, 2, 1)
    d["valid_continuation"][0, 2] = False
    np.savez(p, **d)
    with pytest.raises(ValueError, match="continuous"):
        fit._data(p, 3, 2)


def test_physical_pair_checks_and_hash():
    x, y = np.arange(6).reshape(3, 2), np.array([[-3.0, 0], [0, 3.0], [1, 1.0]])
    key = fit._hash_pairs(fit._pairs(x, y, 2))
    assert key != fit._hash_pairs(fit._pairs(x[::-1], y[::-1], 2))
    assert key != fit._hash_pairs(fit._pairs(x, y + np.array([[0, 1], [0, 0], [0, 0]]), 2))
    assert key != fit._hash_pairs(fit._pairs(x[:0], y[:0], 2))
    for bad in (y[:, 0], y[:-1], y * 1.001, y + np.nan, y.astype(complex)):
        with pytest.raises(ValueError):
            fit._pairs(x, bad, 2)


@pytest.mark.parametrize(
    "change",
    [
        {"updates": 0},
        {"batch": 5},
        {"width": 0},
        {"seed": -1},
        {"count": 0},
        {"H": 0},
        {"lr": np.nan},
        {"lr": 0},
        {"snapshots": [1, 1]},
        {"snapshots": [4]},
    ],
)
def test_invalid_training_schedules(change):
    settings = {
        "updates": 3,
        "batch": 8,
        "seed": 1,
        "width": 4,
        "count": 2,
        "H": 1,
        "lr": 1e-3,
        "post": True,
        "snapshots": (),
    }
    with pytest.raises(ValueError):
        fit._schedule(**(settings | change))


def test_draw_fingerprints_retain_multiplicity_and_order():
    def trace(*steps):
        seen = np.zeros(3, dtype=bool)
        chain = None
        for seq in steps:
            chain = fit._record_draw(seen, chain, np.asarray(seq))
        return chain, seen.tolist()

    first = trace([0, 2, 2], [0, 0])
    assert first[1] == [True, False, True]
    assert first == trace([0, 2, 2], [0, 0])
    assert first != trace([2, 0, 2], [0, 0])
    assert first != trace([0, 2], [0, 0])
    assert first != trace([0, 2], [2, 0, 0])


def test_exposure_includes_the_minibatch_tail():
    assert [fit._exposure(7, 4, u, False) for u in range(6)] == [0, 4, 7, 11, 14, 18]
    assert fit._exposure(8 * 499, 512, 800, False) == 399200
    assert fit._exposure(8 * 436, 512, 400, True) == 204800
    assert fit._exposure(3, 512, 4, False) == 12
