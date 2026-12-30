"""Researcher-only source verification and independent checks of saved teacher supervision."""

import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from experiments.boundary import history
from experiments.pendulum_students import labels
from rechunk.io import digest, read_json, sha256
from rechunk.recovery import pendulum


def test_full_boundary_bank_import_and_alignment(tmp_path):
    source = Path(os.environ.get("SHIFT_BOUNDARY", "runs/boundary-full"))
    if not source.exists():
        pytest.skip("Set SHIFT_BOUNDARY to a completed full boundary study including bc/d3")
    snapshot = labels.snapshot(source, labels=True)
    assert len(snapshot["receipts"]) == 102
    dest = tmp_path / "import"
    labels.import_bank(source, dest, snapshot, [16, 64])
    assert snapshot == labels.snapshot(source, labels=True) == read_json(dest / "source.json")
    assert snapshot["checkpoint"] == sha256(dest / "model.pt")
    bank = read_json(dest / "bank.json")
    data = history.load_arrays(dest / "d3.npz")
    with open(dest / "attempts.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    accepted = {
        (int(r["B"]), r["method"], int(r["start"])): int(r["restart"])
        for r in rows
        if r["accepted"] == "True"
    }
    assert len(accepted) == sum(r["accepted"] == "True" for r in rows)
    assert Counter((int(r["B"]), r["method"]) for r in rows) == Counter(
        {(B, m): 400 * (8 if m == "shooting" else 1) for B in (16, 64) for m in labels.METHODS}
    )
    for B in (16, 64):
        natural = {
            m: {j for b, name, j in accepted if name == m and b == B} for m in labels.METHODS
        }
        overlap = set.intersection(*natural.values())
        for m in labels.ARMS:
            generator = m if m in labels.METHODS else "constrained"
            for pool, ids in (
                ("matched", sorted(overlap)),
                ("natural", sorted(natural[generator])),
            ):
                x, u = labels.examples(dest, B, B, pool, m)
                step_x, step_u = labels.examples(dest, B, 1, pool, m)
                assert len(x) == len(ids) and len(step_x) == B * len(ids)
                np.testing.assert_array_equal(step_x[::B], x)
                np.testing.assert_array_equal(step_u[:, 0], u.ravel())
                pool_row = next(
                    r
                    for r in read_json(dest / "pools.json")
                    if (r["B"], r["arm"], r["pool"]) == (B, m, pool)
                )
                assert pool_row["ids_sha256"] == digest(ids)
                for k, j in enumerate(ids):
                    s = bank["starts"][j]
                    i, t = s["episode"], s["time"]
                    assert data["train_ids"][i] == s["episode_id"]
                    np.testing.assert_array_equal(
                        x[k], data["x"][i, t] if m == "duplicate" else s["query"]
                    )
                    if m in ("copied", "duplicate"):
                        np.testing.assert_array_equal(u[k], data["u"][i, t : t + B, 0])
                if m in labels.METHODS and ids:
                    # An independent sequential replay catches offset errors hidden by array flattening.
                    z = x.copy()
                    for k in range(B):
                        np.testing.assert_allclose(z, step_x[k::B], rtol=0, atol=2e-11)
                        z = pendulum.exact_step(z, u[:, k : k + 1])
                    target = np.stack(
                        [
                            data["x"][s["episode"], s["time"] + B]
                            for s in (bank["starts"][j] for j in ids)
                        ]
                    )
                    diff = z - target
                    diff[:, 0] = np.arctan2(np.sin(diff[:, 0]), np.cos(diff[:, 0]))
                    assert (
                        np.max(np.linalg.norm(diff / pendulum.STATE_SCALE, axis=1))
                        <= bank["epsilon"] + 2e-11
                    )
