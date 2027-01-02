"""Invented training rows and decisions. No rollouts, scoring physics, rendering or network."""

import csv
import json
from itertools import product

import numpy as np
import pytest

from experiments.peano import pushing
from experiments.peano import pushing_refit_report as refit
from experiments.pushing_horizons.metrics import METRICS
from rechunk.io import read_json, write_csv, write_json


def _window(path, ids, value):
    np.savez(
        path,
        ids=ids,
        x=np.repeat(np.asarray(ids)[:, None], 8, axis=1),
        u=np.full((len(ids), 16, 2), value),
    )


def _policy(folder, name, radius, ids, groups, final):
    cohort = {"policy": name, "ids": ids, "fallback": False}
    if radius:
        cohort["pulse_mm"] = radius
    write_json(folder / "cohort.json", cohort)
    if ids:
        _window(folder / "windows.npz", ids, 0.1 if name == "CCIL-MS" else 0.2)
    rows = []
    for group, (_, q, events) in enumerate(groups):
        x = np.zeros((len(events), 20 - q, 8))
        x[:, -1, 0] = int(final)
        np.savez(
            folder / f"eval-{group}.npz",
            x=x,
            u=np.zeros((len(events), 19 - q, 2)),
            goal=np.zeros(3),
        )
        for i, record in enumerate(events):
            rows.append(
                dict(
                    record,
                    group=group,
                    row=i,
                    handoff_step=q,
                    policy=name,
                    **({"pulse_mm": radius} if radius else {}),
                    success=True,
                    final_success=final,
                    distinct_labels=len(ids),
                    fallback=False,
                )
            )
    write_csv(folder / "evaluation.csv", rows)


@pytest.fixture
def study(tmp_path, monkeypatch):
    parent, root = tmp_path / "source", tmp_path / "new"
    cfg = {
        "study": "pushing",
        "profile": "full",
        "seeds": [7, 9],
        "kinds": ["exact"],
        "horizons": [16],
        "geometries": ["standard"],
        "shards": 1,
        "pulses_mm": [25, 50, 80],
        "parent_from": str(parent),
        "refit_from": str(tmp_path / "retry"),
        "run_id": "mock",
        "wandb": "disabled",
    }
    monkeypatch.setattr(
        pushing,
        "settings",
        lambda _: {"K": 4, "repeats": 1, "offsets": [0], "phases": {"contact": 0}},
    )

    def score(x, *_):
        # The final frame of the fabricated trace encodes its binary decision.
        scores = {k: np.zeros(len(x)) for k in METRICS}
        scores["final_success"] = x[:, -1, 0]
        scores["success"] = np.ones(len(x))
        return scores

    monkeypatch.setattr(refit.report, "score", score)
    clips = {}
    monkeypatch.setattr(
        refit.telemetry.Logger,
        "movie",
        lambda self, key, tracks, **kw: clips.update({key: tracks}),
    )
    monkeypatch.setattr(refit, "write_gallery", lambda *a: None)
    state = [0.0] * 8
    groups = [
        ["nominal", 0, [{"type": "nominal", "phase": "reset", "draw": 0, "state": state}]],
        [
            "contact",
            4,
            [
                {
                    "type": "controlled",
                    "phase": "contact",
                    "dx": 0,
                    "dy": 0,
                    "draw": 0,
                    "state": state,
                },
                {"type": "natural", "phase": "contact", "draw": 0, "state": state},
            ],
        ],
    ]
    for seed in cfg["seeds"]:
        base = parent / pushing.base_id(seed)
        write_json(base / "handoffs.json", groups)
        np.savez(base / "data.npz", x=np.zeros((1, 20, 8)), goal=np.zeros(3))
    cells = {}
    for seed, radius in product(cfg["seeds"], cfg["pulses_mm"]):
        added = [1] if seed == 9 or radius == 80 else []
        ids = [0, 1, 2]
        cells[seed, radius] = {"seed": seed, "pulse_mm": radius, "added": added, "ids": ids}
        folder = root / "prepare" / f"s{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        _window(folder / f"r{radius:03d}.npz", ids, 0.2)
    write_json(root / "prepare/selection.json", {"cells": list(cells.values())})
    paths = refit._paths(root, cfg, cells)
    for (seed, radius, name), folder in paths.items():
        if name == refit.BC:
            _policy(folder, name, radius, [], groups, False)
            continue
        changed = bool(cells[seed, radius]["added"])
        if name == refit.NEW and not changed:
            continue
        display = "Constrained PATCH" if name in (refit.OLD, refit.NEW) else name
        pool = [0, 2] if name == "PATCH" or (name == refit.OLD and changed) else [0, 1, 2]
        final = name == refit.NEW or (name == refit.OLD and not changed)
        _policy(folder, display, radius, pool, groups, final)
    return root, cfg, paths, clips


def _read(path):
    with path.open() as f:
        return [r for r in csv.DictReader(f) if r.get("split", "controlled") == "controlled"]


def test_reused_policies_are_paired_once_with_fresh_fits(study):
    root, cfg, paths, clips = study
    refit.run(root, cfg, {"id": "report"})
    out = root / "report"
    provenance = _read(out / "provenance.csv")
    assert len(provenance) == 26 and sum(r["source"] == "refit" for r in provenance) == 4
    assert len({r["folder"] for r in provenance}) == 24
    assert paths[7, 25, refit.NEW] == paths[7, 25, refit.OLD]
    assert paths[9, 25, refit.NEW] != paths[9, 25, refit.OLD]
    summary = _read(out / "summary.csv")
    assert len(summary) == 13 and all(r["fits"] == "2" for r in summary)
    assert sum(r["policy"] == refit.BC for r in summary) == 1
    deltas = _read(out / "deltas.csv")
    assert len(deltas) == 12
    by_pair = {(int(r["pulse_mm"]), r["comparator"]): r for r in deltas}
    # One budget pair is unchanged and the other improves on its one trial.
    row = by_pair[25, refit.OLD]
    assert float(row["delta_final_success_pp"]) == 50
    assert float(row["delta_final_success_lo"]) < 0 < float(row["delta_final_success_hi"])
    assert float(by_pair[80, refit.OLD]["delta_final_success_pp"]) == 100
    assert float(by_pair[25, "CCIL-MS"]["delta_final_success_pp"]) == 100
    assert all(float(r["delta_success_pp"]) == 0 for r in deltas)
    paired = _read(out / "paired.csv")
    assert len(paired) == 24
    assert sum(int(r["wins_final_success"]) for r in paired if r["comparator"] == refit.OLD) == 4
    assert set(clips) == {"contact-r025-s9", "contact-r050-s9", "contact-r080-s9"}
    tracks = clips["contact-r025-s9"]
    assert tracks[refit.NEW][-1, 0] == 1 and tracks[refit.OLD][-1, 0] == 0
    assert "Adding 4 labels changed 4 of 6" in (out / "report.md").read_text()
    keys = [
        k for line in (out / "metrics.jsonl").read_text().splitlines() for k in json.loads(line)
    ]
    assert len(keys) == len(set(keys))
    assert f"deltas/r080/{refit.NEW}-vs-CCIL-MS/delta_final_success_pp" in keys


@pytest.mark.parametrize("error", ["repeat", "missing", "ids", "cohort", "u", "query", "trial"])
def test_unpaired_or_changed_inputs_fail(study, error):
    root, cfg, paths, clips = study
    new = paths[9, 25, refit.NEW]
    if error in ("repeat", "missing", "ids"):
        path = root / "prepare/selection.json"
        selection = read_json(path)
        cells = selection["cells"]
        if error == "repeat":
            cells.append(cells[0])
        elif error == "missing":
            cells.pop()
        else:
            cells[-1]["added"] = [2]
        write_json(path, selection)
    elif error == "cohort":
        path = new / "cohort.json"
        write_json(path, dict(read_json(path), fallback=True))
    elif error == "u":
        _window(new / "windows.npz", [0, 1, 2], 0.21)
    elif error == "query":
        path = paths[9, 25, "CCIL-MS"] / "windows.npz"
        with np.load(path) as archive:
            arrays = dict(archive)
        arrays["x"][0, 0] = 9
        np.savez(path, **arrays)
    elif error == "trial":
        path = new / "evaluation.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        rows[1]["final_success"] = False
        write_csv(path, rows)
    with pytest.raises(ValueError, match="Duplicate|Incomplete|training|fallback|Inconsistent"):
        refit.run(root, cfg, {"id": "report"})
    assert not clips
