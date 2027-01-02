"""Invented decisions and policy outcomes. No simulation, training, rendering or tracking."""

import csv
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from experiments.peano import pushing, pushing_coverage, pushing_paths
from experiments.peano import pushing_paths_report as paths
from experiments.pushing_horizons.metrics import METRICS
from rechunk.io import write_csv, write_json


def _audits(b):
    def row(method, i):
        reject = method == "lift" and i == 1
        return dict(
            id=i,
            method=method,
            condition=("natural", "assisted")[i],
            time=0,
            accepted=not reject,
            reason="bounds" if reject else "ok",
            bounded_attempted=method == "constrained" and i == 1,
            active_bounds=i * 2 * b,
            solver_seconds=5 if reject else 1,
            model_calls=1,
            derivative_calls=1,
            improved_at_k=False,
            helped=False,
            **dict.fromkeys(pushing_coverage.BENEFITS, 0),
        )

    return {("exact", b, "standard", m): {i: row(m, i) for i in range(2)} for m in paths.PRIMARY}


@pytest.mark.parametrize("b", [8, 24, 32])
def test_costs_include_failures_and_activity_counts_only_corrected_commands(b):
    audits = _audits(b)
    tables = pushing_coverage.summarize(1, 50, audits, horizon=b)
    assert all(r["B"] == b for rows in tables.values() for r in rows)
    assert len(tables["overlap"]) == 3 * 6
    pooled = {r["method"]: r for r in tables["coverage"] if r["condition"] == "pooled"}
    assert pooled["lift"]["mean_solver_seconds"] == 3
    assert pooled["constrained"]["bounded_accepted"] == 1
    assert pooled["constrained"]["accepted_with_active_bounds"] == 1
    audits["exact", b, "standard", "constrained"][1]["active_bounds"] += 1
    with pytest.raises(ValueError, match="active component"):
        pushing_coverage.summarize(1, 50, audits, horizon=b)


def _events(n, collision):
    hits = np.zeros(n, dtype=bool)
    hits[0] = collision
    return dict(
        collision=hits,
        crossed=np.ones(n, bool),
        safe_final_success=~hits,
        clearance_m=np.where(hits, -0.02, 0.02),
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"safe_final_success": np.ones(2, bool)},
        {"collision": np.zeros(3)},
        {"crossed": np.array([0, 2])},
        {"clearance_m": np.array([np.nan, 0.1])},
        {"clearance_m": np.array([0.1, 0.1])},
    ],
)
def test_passage_requires_paired_and_consistent_events(bad):
    scores = {"controlled": {"final_success": np.ones(2, bool)}}
    with pytest.raises(ValueError):
        paths._merge_passage(scores, {"controlled": {**_events(2, True), **bad}})


def _annotate(groups, data, cfg):
    for _, _, rows in groups:
        for row in rows:
            row.update(prefix_collision=False, prefix_clearance_m=0.1)


def test_changed_prefix_rejected_without_overwriting_saved_values(monkeypatch):
    monkeypatch.setattr(pushing_paths, "annotate_handoffs", _annotate)
    groups = [["contact", 4, [dict(prefix_collision=False, prefix_clearance_m=0.2)]]]
    with pytest.raises(ValueError, match="inherited"):
        paths._check_prefixes(groups, {}, {})
    assert groups[0][2][0]["prefix_clearance_m"] == 0.2


def _records(root, config):
    """Two handoffs per policy, one failed Direct fit and an assisted bound restart."""
    reference = root / "reference"
    write_json(reference / "gate.json", {"test": True})
    demo = dict(x=np.zeros((1, 25, 8)), u=np.zeros((1, 24, 2)), goal=np.zeros(3))
    np.savez(reference / "data.npz", **demo)
    groups = [
        ["nominal", 0, [dict(type="nominal", phase="reset", draw=0)]],
        [
            "contact",
            4,
            [dict(type="controlled", phase="contact", dx=0, dy=y, draw=0) for y in (0, 0.03)]
            + [dict(type="natural", phase="contact", draw=0)],
        ],
    ]
    if config["maneuver"] == "passage":
        _annotate(groups, {}, {})
    for seed in config["seeds"]:
        base = root / pushing.base_id(seed)
        write_json(base / "handoffs.json", groups)
        np.savez(base / "data.npz", **demo)
        for radius in config["pulses_mm"]:
            bank = []
            for i, cond in enumerate(("natural", "assisted")):
                u = [[0, i * radius / 1000]] * 4
                bank.append(dict(id=i, time=0, draw=0, condition=cond, requested=u, prefix=u))
            write_json(base / paths.bounds.bank_name(radius), bank)

    for stage in pushing.graph(config):
        for task in stage["tasks"]:
            if stage["name"] not in ("teacher", "student"):
                continue
            folder, b = root / task["id"], task["B"]
            method = task["method"]
            fallback = method == "direct" and b == 8 and task["seed"] == 2
            if stage["name"] == "teacher":
                audit = _audits(b)["exact", b, "standard", method]
                for row in audit.values():
                    row["pulse_mm"] = task["pulse_mm"]
                    if fallback:
                        row.update(accepted=False, reason="rank")
                write_csv(folder / "physical.csv", audit.values())
                continue
            ids = [] if not b or fallback else ([0] if method == "lift" else [0, 1])
            cohort = dict(policy=task["policy"], ids=ids, fallback=fallback)
            if b:
                cohort["pulse_mm"] = task["pulse_mm"]
            write_json(folder / "cohort.json", cohort)
            if ids:
                np.savez(
                    folder / "windows.npz",
                    ids=ids,
                    x=np.zeros((len(ids), 8)),
                    u=np.zeros((len(ids), 16, 2)),
                )
            np.savez(folder / "eval-1.npz", x=np.zeros((3, 21, 8)))


def _rows(folder, name, **criteria):
    with (folder / f"{name}.csv").open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in criteria.items())]


@pytest.mark.parametrize("maneuver", ["passage", "s-curve"])
def test_report_preserves_pose_scores_pairs_trials_and_flags_missing_fits(
    tmp_path, monkeypatch, maneuver
):
    config = dict(
        maneuver=maneuver,
        prediction=16,
        pulses_mm=[50, 80],
        horizons=[8, 16],
        seeds=[1, 2],
        profile="pilot",
        study="pushing",
        kinds=["exact"],
        geometries=["standard"],
        shards=1,
        bounded_max_steps=512,
        wandb="disabled",
        run_id="mock",
    )
    _records(tmp_path, config)
    cfg = dict(
        K=4,
        H=16,
        train_times=[0],
        draws=1,
        repeats=1,
        offsets=[0],
        offsets_y=[0, 0.03],
        phases={"contact": 0},
    )
    counts = dict(contact=2, controlled=2, natural=1, nominal=1)

    def labels(root, config, task, subcfg, data, bank, method, *, audit):
        assert subcfg["B"] == task["B"]
        return {
            i: dict(query=np.zeros(8), actions=np.zeros((16, 2)))
            for i, r in audit.items()
            if r["accepted"]
        }

    def scores(*args, **kwargs):
        return {split: {k: np.ones(n, bool) for k in METRICS} for split, n in counts.items()}

    def passage(folder, groups, gate):
        assert gate == {"test": True}
        hit = folder.name != "patch" or "s2" in folder.parts
        return {split: _events(n, hit) for split, n in counts.items()}

    logger = Mock()
    monkeypatch.setattr(pushing, "settings", lambda _: cfg)
    monkeypatch.setattr(paths.pushing_jobs, "_labels", labels)
    monkeypatch.setattr(paths.report, "_scores", scores)
    monkeypatch.setattr(pushing_paths, "passage_scores", passage)
    monkeypatch.setattr(pushing_paths, "annotate_handoffs", _annotate)
    monkeypatch.setattr(paths.telemetry, "session", lambda *args: nullcontext(logger))
    monkeypatch.setattr(paths, "write_gallery", Mock())
    paths.run(tmp_path, config, {"id": "report"})
    out = tmp_path / "report"
    assert logger.movie.call_count == 4
    assert len({c.args[0] for c in logger.metrics.call_args_list}) == logger.metrics.call_count
    assert len(_rows(out, "trials", split="controlled")) == 2 * (2 + 4 * 6) * 2
    assert len(_rows(out, "summary", policy="Continued BC", split="controlled")) == 1
    cell = dict(B=8, pulse_mm=50, split="controlled")
    [direct] = _rows(out, "summary", **cell, policy="Direct")
    assert (direct["fits"], direct["fallbacks"], direct["excluded_seeds"]) == ("1", "1", "[2]")
    [paired] = _rows(out, "deltas", **cell, policy="PATCH", comparator="CCIL-MS")
    assert float(paired["delta_final_success_pp"]) == 0
    assert (
        len(_rows(out, "deltas", **cell, policy=paths.MATCHED[0], comparator=paths.MATCHED[1])) == 1
    )
    assert (
        len(_rows(out, "deltas", B=16, split="controlled", policy="PATCH", comparator="PATCH B=8"))
        == 2
    )
    if maneuver == "passage":
        assert float(paired["delta_safe_final_success_pp"]) == 25
        assert float(paired["delta_safe_final_success_sd"]) == pytest.approx(50 / np.sqrt(2))
        assert _rows(out, "trials")[0]["prefix_clearance_m"] == "0.1"
        assert "Safe final %" in (out / "report.md").read_text()
    else:
        assert "delta_safe_final_success_pp" not in paired
        assert "Safe final %" not in (out / "report.md").read_text()

    np.savez(tmp_path / pushing.base_id(1) / "data.npz", x=np.ones((1, 25, 8)))
    with pytest.raises(ValueError, match="Different pushing demonstration"):
        paths.run(tmp_path, config, {"id": "report"})
