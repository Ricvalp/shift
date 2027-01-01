"""Artificial summaries and receipts only. No scientific execution."""

from statistics import mean

import pytest

from experiments.peano import design, pendulum, state
from experiments.peano import pendulum_combine as combine
from experiments.peano.pendulum_report import scopes
from rechunk.io import digest, write_json


def summaries(delta):
    cfg = pendulum.settings("full", 3322)
    result = []
    for h in (1, 64):
        for pool, arms in pendulum.pools(cfg):
            if pool.startswith("equal-"):
                if pool != "equal-0":
                    continue
                pool = "equal"
            for arm in arms:
                values = [0.4 + (delta if arm == "constrained" else 0)] * 5
                for scope in scopes([]):
                    result.append(
                        {
                            "H": h,
                            "arm": arm,
                            "pool": pool,
                            "scope": scope,
                            "fits": 5,
                            "by_fit": values,
                            "hold": mean(values),
                            "fallback": False,
                        }
                    )
    return result


def _fake_result(index):
    d = 3322 + index
    resets = {(d, j) for j in range(100)}
    scores = combine._rates(summaries((index - 1) / 100), pendulum.settings("full", d))
    return d, "same", str(d), resets, scores


def test_five_independent_banks_and_ties(monkeypatch):
    metadata = [_fake_result(i) for i in range(5)]
    monkeypatch.setattr(combine, "_read", lambda path: metadata[path])
    report = combine.combine(range(5))
    # The five data-level differences are -1, 0, 1, 2 and 3 percentage points.
    assert "64 | natural | late | CCIL-MS | 41.00 | 40.00 | +1.00 | [-0.96, +2.96] | 3/5" in report
    with pytest.raises(ValueError, match="Repeated"):
        combine.combine([0, 1, 2, 3, 3])
    metadata[0][-1][64, "natural", "constrained", "late"] = None
    assert "64 | natural | late | CCIL-MS | — | — | BC fallback" in combine.combine(range(5))
    metadata[0] = (3322, "different", *metadata[0][2:])
    with pytest.raises(ValueError, match="Incompatible"):
        combine.combine(range(5))


def _plan(root, d):
    config = {
        "study": "pendulum",
        "profile": "full",
        "data_seed": d,
        "seeds": [1, 2, 3, 4, 5],
        "confirm": False,
    }
    spec = {
        "schema": design.SCHEMA,
        "config": config,
        "software": "synthetic",
        "stages": design.graph(config),
    }
    plan = dict(spec, run_id=digest(spec))
    write_json(root / "plan.json", plan)
    return plan


def _cases():
    cases = []
    for i in range(100):

        def add(branch, role, time, radius=0.0, episode=i):
            cases.append(
                {
                    "episode": episode,
                    "theta": episode,
                    "omega": 0.0,
                    "time": time,
                    "radius": radius,
                    "steps": 300 if branch == "duration" else 500 - time,
                    "branch": branch,
                    "role": role,
                }
            )

        add("original", "clean", 0)
        for t in (100, 350):
            for branch in ("original", "duration"):
                add(branch, "anchor", t)
                for radius in (0.5, 1.0, 2.0, 4.0):
                    add(branch, "perturbed", t, radius)
        for radius in (1.5, 2.5, 3.0):
            add("late", "perturbed", 350, radius)
    return cases


def test_verify_confirmation_plan_and_report_hashes(tmp_path):
    _plan(tmp_path, 3321)
    with pytest.raises(ValueError, match="fresh full"):
        combine._read(tmp_path)
    d = 3322
    plan = _plan(tmp_path, d)
    cfg = pendulum.settings("full", d)
    write_json(tmp_path / "data/teacher.json", {"data_seed": d})
    write_json(tmp_path / "data/inputs.json", {"d3": {"x": {"sha256": "synthetic"}}})
    write_json(tmp_path / "data/bank.json", {"bank_id": "source"})
    bank = {
        "split": "test",
        "episodes": 100,
        "cases": _cases(),
        "source_bank": "source",
        "seed": cfg["eval_seed"],
    }
    write_json(tmp_path / "bank/bank.json", dict(bank, bank_id=digest(bank)))
    report = tmp_path / "report/summary.json"
    write_json(report, summaries(0.1))
    checksums = {}
    for task, parents in state.dependencies(plan).items():
        row = {
            "run_id": plan["run_id"],
            "task": task,
            "parents": {p: checksums[p] for p in parents},
            "files": state.files(tmp_path / task) or {"fixture": "unused"},
        }
        checksums[task] = digest(row)
        write_json(state.marker(tmp_path, task), dict(row, checksum=checksums[task]))
    assert combine._read(tmp_path)[0] == d
    write_json(report, summaries(0.2))
    with pytest.raises(ValueError, match="Files changed"):
        combine._read(tmp_path)
    state.marker(tmp_path, "data").unlink()
    with pytest.raises(ValueError, match="Missing completed input"):
        combine._read(tmp_path)
