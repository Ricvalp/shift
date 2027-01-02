"""Small synthetic banks for proposal pairing, identity, and control semantics."""

from types import SimpleNamespace

import numpy as np
import pytest

from rechunk.artifacts import Journal
from rechunk.io import digest, write_json

pytest.importorskip("mujoco")
pytest.importorskip("torch")

from experiments.panda import study_collection as collection  # noqa: E402
from experiments.panda import study_jobs as jobs
from experiments.panda.study_protocol import FAMILIES  # noqa: E402


@pytest.mark.parametrize("defect", ["none", "omitted", "stale", "corrupt", "wrong_method"])
def test_unequal_method_proposals_are_rejected(tmp_path, defect):
    rows = [dict(id=str(i), q=i + 4) for i in range(5)]
    write_json(tmp_path / "base/s7/proposals.json", rows)
    for family, methods in FAMILIES.items():
        for i in range(2):
            path = tmp_path / f"teacher/s7/{family}/{i}/candidates.jsonl"
            journal = Journal(path)
            for item in rows[i::2]:
                results = {method: dict(ok=False, reason="no_drift") for method in methods}
                row = dict(proposal=digest(item), results=results)
                if family == "direct" and item["id"] == "1":
                    if defect == "omitted":
                        continue
                    if defect == "stale":
                        row["proposal"] = digest(rows[3])
                    if defect == "wrong_method":
                        row["results"] = {"shooting": results["direct"]}
                journal.get(item["id"], lambda row=row: row)
            if family == "direct" and i == 1 and defect == "corrupt":
                path.write_text(path.read_text().replace("no_drift", "unexpected"))
    if defect == "none":
        bank = collection.bank_from_shards(tmp_path, {"shards": 2}, 7)
        assert [r["q"] for r in bank] == list(range(4, 9))
        assert all(set(r["results"]) == set(collection.METHODS) for r in bank)
    else:
        with pytest.raises(ValueError):
            collection.bank_from_shards(tmp_path, {"shards": 2}, 7)


def test_pools_preserve_order_and_distinguish_the_two_controls(monkeypatch):
    x = np.arange(10)[:, None]
    u = x[:, None, :] + 100
    monkeypatch.setattr(jobs.policy, "windows", lambda ref: (x, u))
    bank = []
    for q in (7, 4, 8):
        methods = dict(lift=True, constrained=True, direct=q != 4, shooting=q != 7)
        results = {key: dict(ok=ok, u=[[i + 1]]) for i, (key, ok) in enumerate(methods.items())}
        bank.append(dict(id=str(q), q=q, obs=[-q], results=results))

    def pool(name):
        return jobs.examples(None, bank, name)

    assert pool("shared_lift")[0] == pool("shared_direct")[0] == ["7", "8"]
    assert pool("paired_constrained")[0] == pool("paired_shooting")[0] == ["4", "8"]
    assert pool("copy")[0] == pool("duplicate")[0] == pool("constrained")[0]
    np.testing.assert_array_equal(pool("copy")[1][0], pool("constrained")[1][0])
    np.testing.assert_array_equal(pool("copy")[1][1], u[[7, 4, 8]])
    np.testing.assert_array_equal(pool("duplicate")[1][0], x[[7, 4, 8]])
    np.testing.assert_array_equal(pool("duplicate")[1][1], u[[7, 4, 8]])
    assert jobs.examples(None, bank[:1], "paired_constrained") == ([], None)
    assert pool("continued") == pool("frozen") == ([], None)


def test_replay_checks_last_internal_coordinate(monkeypatch):
    ref = {"u": np.zeros((16, 8))}
    row = dict(id="p", t=0, q=4, prefix=np.zeros((4, 8)))

    def path(x, cmd):
        state = np.zeros((len(cmd) + 1, 53))
        state[-1, -1] = np.sum(cmd)
        return state

    dyn = SimpleNamespace(path=path, encode=lambda d: None, residual=np.subtract)
    monkeypatch.setattr(collection, "native", lambda *a: None)

    def invalid(*args, **kw):
        return SimpleNamespace(ok=True, u=np.full((8, 8), 0.01))

    monkeypatch.setattr(collection, "solve", invalid)
    with pytest.raises(ValueError, match="endpoint"):
        collection.attempt(None, ref, dyn, row, ["lift"], {"solver": {"endpoint_tol": 1e-4}})
