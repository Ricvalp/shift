"""Invented manifest, decision-table and journal fixtures. No physics, fits, or tracking."""

import csv
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.pendulum_ab import design, evaluate, report, study
from rechunk.io import read_json, sha256, write_csv, write_json

KINDS = ["ccil", "standard", "multistep"]
CFG = dict(restarts=2, horizons=[1, 64], solver={"endpoint_tol": 1e-6})
BANK = dict(
    starts=[dict(start=i, anchor=0, episode_id=11, time=3, radius=0.1) for i in range(3)],
    epsilon=0.1,
    envelope=5.0,
)
LOG = SimpleNamespace(metrics=lambda *args: None)


def test_order_and_prerequisites():
    graph = design.cells(KINDS)
    assert design.requested(graph, ["a"]) == ["a-" + k for k in KINDS]
    assert design.requested(graph, ["b3"]) == [f"{p}-{k}" for p in ("a", "b1", "b3") for k in KINDS]
    assert design.requested(graph, ["b2"]) == [
        "a-standard",
        "b1-standard",
        "fit-silu",
        "b2-silu",
        "fit-softplus",
        "b2-softplus",
        "fit-tanh",
        "b2-tanh",
    ]
    assert design.requested(graph, ["b3", "a", "b2", "b1"]) == list(graph)
    for n, c in graph.items():
        assert all(list(graph).index(p) < list(graph).index(n) for p in c["needs"])


def test_gate_has_no_access_to_physics():
    path = np.array([[0, 0], [1, 1], [2, 0]])
    model = SimpleNamespace(
        limit=3, path=lambda *args: path, distance=lambda x, y: np.linalg.norm(x - y)
    )

    def gate(goal, v=3.0, limit=1.0):
        return evaluate.gate(model, None, np.full((2, 1), v), goal, [0, 0], 0.2, limit)

    assert gate([2, 0])["model_valid"] and gate([2, 0])["recorded_miss"] == 2
    assert gate([0, 0])["reason"] == "model_miss"
    assert gate([2, 0], limit=0.99)["reason"] == "model_envelope"
    assert gate([2, 0], v=np.nextafter(3.0, 4.0))["reason"] == "bounds"
    assert gate([2, 0], v=np.nan)["reason"] == "bounds"


def _trials(methods):
    for start in BANK["starts"]:
        for target in design.TARGETS:
            for m in methods:
                for h in CFG["horizons"]:
                    j = start["start"]
                    ok = j != 2 or target == "replay"
                    chosen = int(m == "shooting" and h == 64) if ok else None
                    valid = (h == 64) if ok and j != 1 else None
                    r = dict(
                        start,
                        method=m,
                        horizon=h,
                        target=target,
                        attempts=[
                            dict(restart=k, model_valid=ok and k >= chosen)
                            for k in range(2 if m == "shooting" else 1)
                        ],
                        accepted=ok,
                        restart=chosen,
                        reason="ok" if ok else "reject",
                        valid=valid,
                        solver_reason="ok",
                        model_calls=3,
                        derivative_calls=2,
                        seconds=0.01,
                    )
                    for a in r["attempts"]:
                        miss = 1e-7 if a["model_valid"] else 1.0
                        a.update(model_miss=miss, model_max_speed=1, **{target + "_miss": miss})
                    if ok:
                        r.update(model_miss=1e-7)
                        if valid is None:
                            r.update(audit_error="missing")
                        else:
                            r.update(
                                envelope_ok=True, end_error=0, refined_miss=0 if valid else 0.3
                            )
                    yield r


def test_selection_rejects_bad_denominators_restarts_and_false_replays():
    rows = list(_trials(["shooting"]))

    def validate(seq):
        report._validate(seq, BANK, CFG, ["shooting"])

    validate(rows)
    with pytest.raises(ValueError, match="Missing"):
        validate(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        validate(rows + rows[:1])
    with pytest.raises(ValueError, match="first model-valid"):
        validate([dict(rows[0], restart=1)] + rows[1:])
    with pytest.raises(ValueError, match="Inconsistent audit"):
        validate([dict(rows[0], valid=True)] + rows[1:])
    changed = deepcopy(rows)
    changed[0]["attempts"][0]["recorded_miss"] = 1.0
    with pytest.raises(ValueError, match="Wrong model gate"):
        validate(changed)
    subset = [r for r in rows if r["target"] == "recorded"]
    summaries = {r["scope"]: r for r in report._aggregate(subset[::-1], CFG)}
    assert summaries["first"]["recovered"] == 0
    assert summaries["first"]["audit_missing"] == 1
    assert summaries["first"]["failed_replay"] == 1
    assert summaries["any"]["success_ids"] == [0]
    assert summaries["64"]["restart0_recovered"] == 0
    assert summaries["64"]["recovered_pct"] == pytest.approx(100 / 3)
    assert summaries["64"]["starts"] == 3


def test_different_pairs_with_same_marginal_count():
    left = dict(starts=3, scope="1", accept_ids=[0, 1], success_ids=[0], unresolved_ids=[1])
    right = dict(left, accept_ids=[0, 2], success_ids=[2], unresolved_ids=[])
    paired = report.contrast(left, right)
    assert paired["recovered_delta_pp"] == 0
    assert paired["recovered_right_only"] == paired["recovered_left_only"] == 1
    assert paired["accepted_both"] == paired["unresolved_either"] == 1


def test_staged_reports_without_models_or_movies(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "_movies", lambda *args: None)
    graph = design.cells(KINDS)
    original = list(_trials(design.METHODS))
    archived = [
        dict(
            start=r["start"],
            method=r["method"],
            horizon=r["horizon"],
            restart=a["restart"],
            first=r["restart"] == a["restart"],
            valid=r["valid"],
        )
        for r in original
        if r["target"] == "recorded"
        for a in r["attempts"]
    ]
    file = tmp_path / "attempts.csv"
    write_csv(file, archived)
    frozen = dict(path=str(tmp_path), attempts=sha256(file))
    meta = dict(
        cells=graph,
        profile="check",
        comparison=dict(starts=3, exact_successes=2),
        cfg=CFG,
        models={k: frozen for k in KINDS},
    )
    previous = {}
    for name, cell in graph.items():
        out = tmp_path / name
        out.mkdir()
        write_json(out / "frozen.json", dict(model=cell["kind"], bank="test"))
        if cell["analysis"]:
            write_csv(
                out / "recognition.csv",
                [
                    dict(start=0, recognized_recorded=True, recognized_replay=False),
                    dict(start=2, recognized_recorded=False, recognized_replay=False),
                ],
            )
            summary = dict(
                expert_error=0,
                paired_perturbed_error=0,
                corrected_error=0,
                corrected_action_jac_relative=None,
                directional_relative=None,
                finite_relative=0,
                recognized_recorded=1,
                recognized_replay=0,
                corrected=2,
            )
        else:
            rows = list(_trials(design.methods(cell)))
            summary = report.save(rows, out, LOG, BANK, {}, None, dict(meta, cell=name))
            if cell["stage"] == "b1":
                assert summary["replication_differences"] == 0
            assert summary["joint"][0]["recovered"] == 1
            assert summary["joint"][1]["rejected"] == 1
        write_json(out / "summary.json", summary)
        previous[name] = name
        report.collect(tmp_path, meta, previous)
    assert not read_json(tmp_path / "progress.json")["pending"]
    with (tmp_path / "paired.csv").open(newline="") as stream:
        comparisons = list(csv.DictReader(stream))
    assert {r["axis"] for r in comparisons} == {"target", "activation", "shooting", "endpoint"}
    assert all(r["recovered_delta_pp"] == "0.0" for r in comparisons if r["axis"] != "target")
    assert "B=64" in (tmp_path / "report.md").read_text()
    changed = deepcopy(original)
    changed[0]["valid"] = True
    assert len(report._replication(changed, frozen)) == 1


def test_journal_restarts_and_binds_weights(tmp_path, monkeypatch):
    received = []

    def dummy(pending, workers, context):
        for s in pending:
            received.append(s["start"])
            yield dict(start=s["start"])

    monkeypatch.setattr(study, "_pending", dummy)
    context = (dict(analysis=True), BANK)
    records = study.generate(tmp_path, 1, context, "one", LOG)
    assert received == [0, 1, 2]
    received.clear()
    path = tmp_path / "starts.jsonl"
    path.write_bytes(path.read_bytes()[:-6])
    assert study.generate(tmp_path, 1, context, "one", LOG) == records
    assert received == [2]
    with pytest.raises(ValueError, match="weights"):
        study.generate(tmp_path, 1, context, "two", LOG)
    with pytest.raises(ValueError, match="weights"):
        study.generate(tmp_path, 1, (context[0], dict(BANK, epsilon=0.11)), "one", LOG)
