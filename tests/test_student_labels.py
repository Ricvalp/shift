"""Invented examples and mock ledgers only. No scientific execution."""

from pathlib import Path

import numpy as np
import pytest

from experiments.boundary import store
from experiments.pendulum_students import labels
from rechunk.io import digest, sha256, write_json


def test_restart_is_fixed_before_opening_audit():
    rows = [
        {"restart": 0, "model_valid": False, "first": False, "valid": True, "delta": 999},
        {"restart": 1, "model_valid": True, "first": True, "valid": False, "delta": -1},
        {"restart": 2, "model_valid": True, "first": False, "valid": True, "delta": 100},
    ]
    assert labels._decision(rows[::-1], 3) is None
    rows[1]["valid"] = None
    assert labels._decision(rows, 3) is None
    rows[1]["valid"] = True
    assert labels._decision(rows[::-1], 3) is rows[1]
    with pytest.raises(ValueError, match="missing"):
        labels._decision(rows[:-1], 3)
    with pytest.raises(ValueError, match="Repeated"):
        labels._decision(rows + [rows[-1]], 4)
    rows[2]["first"] = True
    with pytest.raises(ValueError, match="inconsistent"):
        labels._decision(rows, 3)


def _fake_pool(folder, empty=False):
    # Distinct episode IDs and times. The terminal state is a sentinel that must never be sampled.
    bank = {
        "starts": [
            {
                "start": i,
                "anchor": i,
                "episode": i % 2,
                "episode_id": 10 + i % 2,
                "time": i,
                "radius": 1,
                "direction": 0,
                "redraws": 0,
                "query": [i, 1],
            }
            for i in range(3)
        ]
    }
    demo = {
        "x": np.arange(20).reshape(2, 5, 2),
        "u": np.arange(8).reshape(2, 4, 1) / 4,
    }
    selected = {}
    supports = [(2, 1), (2, 1, 0), () if empty else (2, 0), (2, 1)]
    for k, (m, ids) in enumerate(zip(labels.METHODS, supports, strict=True)):
        selected[m] = {
            i: (np.array([[i, 1], [9, k], [999, 999]]), np.array([k / 2, i])) for i in ids
        }
    packed = labels._pack(2, selected, bank, demo)
    np.savez(folder / "labels-2.npz", **packed)
    return packed


def test_rows_matched_by_same_original_query_and_offset(tmp_path):
    packed = _fake_pool(tmp_path)
    for k, arm in enumerate(labels.METHODS):
        x, u = labels.examples(tmp_path, 2, 1, "matched", arm)
        np.testing.assert_array_equal(x, [[2, 1], [9, k]])
        np.testing.assert_array_equal(u, [[k / 2], [2]])
        x2, u2 = labels.examples(tmp_path, 2, 2, "matched", arm)
        np.testing.assert_array_equal(x2, x[:1])
        np.testing.assert_array_equal(u2, u.T)
    rows = list(labels._pool_rows(2, packed))
    assert {r["ids_sha256"] for r in rows if r["pool"] == "matched"} == {digest([2])}
    assert [r["single_rows"] for r in rows if r["pool"] == "natural"] == [4, 6, 4, 4, 4, 4]
    x, u = labels.examples(tmp_path, 2, 2, "natural", "direct")
    np.testing.assert_array_equal(x[:, 0], [0, 1, 2])
    np.testing.assert_array_equal(u[:, 1], [0, 1, 2])


def test_duplicate_and_copied_follow_constrained_support(tmp_path):
    _fake_pool(tmp_path)
    x, u = labels.examples(tmp_path, 2, 1, "natural", "duplicate")
    np.testing.assert_array_equal(x, [[12, 13], [14, 15], [4, 5], [6, 7]])
    np.testing.assert_array_equal(u[:, 0], [1.25, 1.5, 0.5, 0.75])
    q, c = labels.examples(tmp_path, 2, 1, "natural", "copied")
    np.testing.assert_array_equal(q, [[1, 1], [9, 3], [2, 1], [9, 3]])
    np.testing.assert_array_equal(u, c)
    states, actions = labels.examples(tmp_path, 2, 2, "natural", "copied")
    np.testing.assert_array_equal(states, q[::2])
    np.testing.assert_array_equal(actions, c.reshape(-1, 2))
    np.testing.assert_array_equal(labels.examples(tmp_path, 2, 1, "natural", "constrained")[0], q)


def test_empty_intersection_and_no_variable_length_targets(tmp_path):
    _fake_pool(tmp_path, empty=True)
    for arm in labels.ARMS:
        x, u = labels.examples(tmp_path, 2, 2, "matched", arm)
        assert x.shape == (0, 2) and u.shape == (0, 2)
    assert labels.examples(tmp_path, 2, 1, "natural", "lift")[1].shape == (0, 1)
    assert labels.examples(tmp_path, 2, 1, "natural", "shooting")[1].shape == (4, 1)
    with pytest.raises(ValueError, match="H="):
        labels.examples(tmp_path, 4, 2, "natural", "lift")


def test_tampered_pairing_and_nonfinite_data_fail_loudly(tmp_path):
    p = _fake_pool(tmp_path)
    for ids in ([0], [2, 2], [5]):
        np.savez(tmp_path / "labels-2.npz", **dict(p, matched_ids=np.array(ids)))
        with pytest.raises(ValueError):
            labels.examples(tmp_path, 2, 2, "matched", "constrained")
    for value in (np.nan, 3.0000001):
        p["constrained_u"][0, 0] = value
        np.savez(tmp_path / "labels-2.npz", **p)
        with pytest.raises(ValueError):
            labels.examples(tmp_path, 2, 1, "natural", "constrained")


def test_acceptance_checks_wrapping_torque_and_recorded_motion(tmp_path, monkeypatch):
    x = [[2, 0], [3, 0], [2 * np.pi, 0]]
    r = {
        "actions": [[3], [-1]],
        "query": x[0],
        "predicted": x,
        "actual": x,
        "solver_ok": True,
        "start": 0,
        "peak": 3,
        "reason": "ok",
        "audit_reason": "ok",
        "envelope_ok": True,
        "model_miss": 0,
        "end_error": 0,
        "refined_miss": 0.005,
        "max_speed": 0,
        "model_max_speed": 0,
        "refined_max_speed": 0,
    }

    def read(**changes):
        return labels._label(dict(r, **changes), np.zeros(2), {"epsilon": 0.01, "envelope": 2}, 2)

    np.testing.assert_array_equal(read()[1], [3, -1])
    for change in (
        {"refined_miss": 0.02},
        {"actions": [[3.01], [0]], "peak": 3.01},
        {"query": x[-1]},
        {"refined_max_speed": 2.01},
        {"end_error": np.nan},
    ):
        with pytest.raises(ValueError):
            read(**change)
    p = _fake_pool(tmp_path)
    monkeypatch.setattr(labels.plant, "exact_step", lambda x, u: x.copy())
    with pytest.raises(ValueError, match="Misaligned"):
        labels._validate_replays(p)


def _mock_source(root: Path):
    # Only checking identities and receipts. These are byte strings, not real tensors.
    meta = {
        "experiment": "pendulum-boundary",
        "profile": "full",
        "schema": 1,
        "seed": 12,
        "resource": "mock",
        "code": "mock",
        "debug_start": None,
        "horizons": labels.design.HORIZONS,
        "source": "/fake/master",
        "matrix": [labels.design.cell("d3c3s3").spec()],
        "cfg": {
            "horizons": labels.design.HORIZONS,
            "frames": 500,
            "batch": 512,
            "bc_width": 128,
            "bc_epochs": 100,
            "bc_lr": 0.001,
            "anchors": 50,
            "directions": 2,
            "radii": [0.5, 1, 2, 4],
            "restarts": 8,
            "data_seed": 77,
        },
    }
    original = {
        "experiment": "pendulum",
        "profile": "full",
        "seed": meta["seed"],
        "cfg": meta["cfg"],
        "code": "mock",
    }
    store.init(root, meta, True)

    def prepare(out):
        (out / "d3.npz").write_bytes(b"mock data")
        (out / "key").write_bytes(b"mock weights")
        write_json(out / "bank.json", {"focus": [], "bank_id": digest([digest({}), {}])})
        write_json(
            out / "inputs.json",
            {
                "bank": digest({}),
                "d3": {},
                "arrays": {},
                "manifest": original,
                "path": meta["source"],
                "checkpoint": sha256(out / "key"),
            },
        )

    def bc(out):
        (out / "model.pt").write_bytes(b"mock weights")
        write_json(
            out / "origin.json", {"source": meta["source"], "checkpoint": sha256(out / "model.pt")}
        )

    done, _ = store.stage(root, meta, {"name": "prepare", "stage": "prepare"}, {}, True, prepare)
    store.stage(
        root,
        meta,
        {"name": "bc/d3", "stage": "bc", "D": 3},
        {"prepare": done["checksum"]},
        True,
        bc,
    )


def test_diagnostics_require_only_verified_bc_and_demos(tmp_path):
    _mock_source(tmp_path)
    first = labels.snapshot(tmp_path, labels=False)
    assert first["data_seed"] == 77 and first["seed"] == 12
    assert set(first["receipts"]) == {"bc/d3", "prepare"}
    assert first == labels.snapshot(tmp_path, labels=False)
    with pytest.raises(FileNotFoundError):
        labels.snapshot(tmp_path, labels=True)
    with pytest.raises(ValueError, match="separate"):
        labels.import_bank(tmp_path, tmp_path / "bad", first, [])
    (tmp_path / "bc/d3/model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Corrupt"):
        labels.snapshot(tmp_path, labels=False)


def test_saved_shard_key_checks_and_no_teacher_fallback(monkeypatch, tmp_path):
    starts = [
        {
            "start": i,
            "anchor": 0,
            "episode": 0,
            "episode_id": 130,
            "time": 0,
            "radius": 0.5,
            "direction": i % 2,
            "redraws": 0,
            "query": [i, 0],
        }
        for i in range(8)
    ]
    bank = {"starts": starts}
    data = {"x": np.zeros((1, 3, 2)), "u": np.zeros((1, 2, 1))}
    records = [
        {
            "horizon": 2,
            "kind": "window",
            "anchor": 0,
            "time": 0,
            "episode_id": 130,
            "labels": 8,
            "expert": data["u"][0],
            "expert_states": data["x"][0],
            "target": data["x"][0, 2],
        }
    ]
    for s in starts:
        for method in ("shooting", "direct", "lift"):
            for k in range(8 if method == "shooting" else 1):
                records.append(
                    dict(
                        s,
                        kind="proposal",
                        horizon=2,
                        method=method,
                        restart=k,
                        eligible=True,
                        target=[0, 0],
                        recorded=[0, 0],
                        first=k == 0,
                        model_valid=True,
                        valid=method != "shooting" or k != 0,
                    )
                )
    monkeypatch.setattr(store, "records", lambda path: iter(records))

    def select():
        return list(labels._shard(tmp_path, "limits", 0, [2], bank, data))

    results = select()
    assert len(results) == 24
    assert {m for _, m, j, _, winner in results if winner is None} == {"shooting"}
    records[1]["recorded"] = [0.1, 0]
    with pytest.raises(ValueError, match="target"):
        select()
    records[1]["recorded"] = [0, 0]
    records.pop()
    with pytest.raises(ValueError, match="restart"):
        select()
