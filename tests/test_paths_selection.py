"""Maneuver development locks from invented CSV counts and receipt chains only."""

import csv
import json
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from experiments.peano import design, paths_selection, pushing, state
from experiments.peano.__main__ import parser
from rechunk.io import digest, read_json, write_csv, write_json


def _groups(cfg, h):
    draws = range(cfg["repeats"])
    groups = [["nominal", 0, [dict(type="nominal", phase="reset", draw=i) for i in draws]]]
    for phase, t in cfg["phases"].items():
        rows = [
            dict(type="controlled", phase=phase, dx=x, dy=y, draw=i, prefix=[0], state=[0])
            for x, y, i in product(cfg["offsets"], cfg["offsets"], draws)
        ]
        rows.extend(dict(type="natural", phase=phase, draw=i, state=[h]) for i in draws)
        groups.append([phase, t + 4, rows])
    return groups


def _row(job, h):
    policy, b, r = job["policy"], job["B"], job.get("pulse_mm")
    # Wrong splits and shared-cohort policies have conspicuously high rates.
    final = 600 if policy in paths_selection.METHODS.values() else 1100
    if not b:
        final = 400
    labels = 5 if b else 0
    if policy == "PATCH" and (h, b, r) == (32, 32, 80):
        final = 750
    if policy == "Constrained PATCH" and b in (12, 32) and r == 80:
        final = 700
    if policy == "CCIL-MS" and (h, b, r) == (32, 24, 50):
        final = 700
    if policy in ("CCIL-MS", "Shared constrained PATCH", "CCIL-MS with constrained PATCH"):
        if (h, b, r, job["seed"]) == (32, 24, 50, 3321):
            labels, final = 0, 400
    if policy == "CCIL-MS" and (h, b, r) == (32, 32, 80):
        final = 641
    safe = 300 if final == 400 else min(final, 500 if (b, r) == (24, 50) else 400)
    row = {k: job[k] for k in ("seed", "B", "policy", "kind", "geometry")}
    row.update(
        pulse_mm=r,
        split="controlled",
        labels=labels,
        fallback=bool(b and not labels),
        trials=1176,
        final_success=final / 1176,
        success=1,
        safe_final_success=safe / 1176,
        crossed=1,
        collision=(final - safe) / 1176,
    )
    return row


def invented(root, name, *, software="original", changed_state=0):
    """Write all plan receipts but only materialize the seven files used by selection."""
    h = 16 if name == "original" else 32
    args = ["plan", "pushing", "--profile", "full", "--shards", "1"]
    cfg = design.configuration(
        parser().parse_args([*args, "--maneuver", name, "--prediction", str(h)])
    )
    plan = dict(
        schema=design.SCHEMA,
        config=cfg,
        stages=design.graph(cfg),
        software={
            "core": digest("core"),
            "extensions": digest(software),
            "dependencies": {"python": "3.11"},
        },
    )
    plan["run_id"] = digest(plan)
    write_json(root / "plan.json", plan)
    groups = _groups(pushing.settings(cfg), h)
    groups[1][2][0]["state"] = [changed_state]
    hashes, rows = {}, []
    for stage in plan["stages"]:
        for job in stage["tasks"]:
            key = job["id"]
            folder = root / key
            if key == "reference":
                folder.mkdir()
                np.savez(folder / "data.npz", x=[1], u=[2], goal=[3])
                if name == "passage":
                    write_json(folder / "gate.json", {})
            if job["stage"] == "inputs":
                write_json(folder / "handoffs.json", groups)
            if job["stage"] == "student":
                rows.append(_row(job, h))
            if key == "report":
                rows.append(dict(rows[0], split="nominal", trials=8, final_success=1))
                write_csv(folder / "seeds.csv", rows)
            receipt = dict(
                task=key,
                run_id=plan["run_id"],
                parents={k: hashes[k] for k in job["depends"]},
                files=state.files(folder) if folder.exists() else {"unused": digest(key)},
            )
            hashes[key] = digest(receipt)
            write_json(state.marker(root, key), dict(receipt, checksum=hashes[key]))
    return root


def test_original_vs_passage_and_operational_ranking(tmp_path):
    left = invented(tmp_path / "short", "original")
    right = invented(tmp_path / "long", "passage")
    original = paths_selection.select([right, left], "original")
    assert str(tmp_path) not in json.dumps(original)
    assert len(original["scores"]) == 4 * 12
    assert original["winners"] == {
        "lift": dict(H=32, B=32, pulse_mm=80),
        "constrained": dict(H=16, B=12, pulse_mm=80),
        "shooting": dict(H=32, B=32, pulse_mm=80),
        "direct": dict(H=16, B=8, pulse_mm=50),
    }
    (fallback,) = (r for r in original["scores"] if r["fallbacks"])
    assert fallback["by_seed"][0]["fallback"] is True
    assert fallback["fallbacks"] == 1
    assert fallback["successes"] == 3200 and fallback["trials"] == 5880
    assert fallback["rate"] == 3200 / 5880
    passage = paths_selection.select([right], "passage")
    assert passage["metric"] == "safe_final_success"
    assert passage["sources"] == original["sources"][1:]
    assert passage["winners"]["lift"] == dict(H=32, B=24, pulse_mm=50)
    with pytest.raises(ValueError, match="exactly"):
        paths_selection.select([right], "original")
    with pytest.raises(ValueError, match="exactly"):
        paths_selection.select([right, right], "passage")


@pytest.mark.parametrize("name", ["switch", "double-rotation", "s-curve"])
def test_serialized_lock_needs_no_runs_and_checks_the_whole_grid(tmp_path, name):
    root = invented(tmp_path / "study", name)
    selection = paths_selection.select([root], name)
    assert selection["metric"] == "final_success" and len(selection["scores"]) == 24
    root.rename(tmp_path / "archived")
    paths_selection.validate(json.loads(json.dumps(selection)))
    for change in (
        lambda s: s["scores"].pop(),
        lambda s: s["scores"][2]["by_seed"].pop(),
        lambda s: s["scores"][2]["by_seed"][1].update(successes=1),
        lambda s: s["winners"]["direct"].update(B=32),
        lambda s: s["sources"][0]["files"].pop("report/seeds.csv"),
        lambda s: s.update(metric="safe_final_success"),
    ):
        changed = deepcopy(selection)
        change(changed)
        with pytest.raises(ValueError):
            paths_selection.validate(changed)


@pytest.mark.parametrize("kwargs", [dict(software="changed"), dict(changed_state=1)])
def test_rejects_unpaired_lengths(tmp_path, kwargs):
    left = invented(tmp_path / "short", "original")
    right = invented(tmp_path / "long", "passage", **kwargs)
    with pytest.raises(ValueError, match="Different"):
        paths_selection.select([left, right], "original")


def test_plan_receipts_and_consumed_files(tmp_path):
    root = invented(tmp_path / "source", "switch")
    clean = read_json(root / "plan.json")
    for change in (
        lambda p: p["config"].update(profile="pilot"),
        lambda p: p["config"].update(horizons=[16]),
        lambda p: p["config"]["seeds"].pop(),
        lambda p: p["stages"][2]["tasks"][0].update(method="wrong"),
    ):
        plan = deepcopy(clean)
        plan.pop("run_id")
        change(plan)
        write_json(root / "plan.json", dict(plan, run_id=digest(plan)))
        with pytest.raises(ValueError, match="development plan"):
            paths_selection.select([root], "switch")
    write_json(root / "plan.json", clean)
    (root / "report/seeds.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed development artifact"):
        paths_selection.select([root], "switch")
    state.marker(root, clean["stages"][2]["tasks"][0]["id"]).unlink()
    with pytest.raises(ValueError, match="Missing completed input"):
        paths_selection.select([root], "switch")


def test_bad_controlled_cells_even_with_valid_report_checksum(tmp_path):
    root = invented(tmp_path / "study", "passage")
    path = root / "report/seeds.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    marker = state.marker(root, "report")
    receipt = read_json(marker)
    receipt.pop("checksum")
    for change in (
        lambda rs: rs.pop(2),
        lambda rs: rs.append(rs[2]),
        lambda rs: rs[2].update(kind="multistep"),
        lambda rs: rs[2].update(safe_final_success="nan"),
        lambda rs: rs[2].update(final_success=0.1234),
        lambda rs: rs[2].update(safe_final_success=1),
        lambda rs: rs[2].update(collision=1),
        lambda rs: rs[2].update(crossed=0),
        lambda rs: rs[2].update(trials=1175),
        lambda rs: rs[2].update(labels=0, fallback=False),
    ):
        changed = deepcopy(rows)
        change(changed)
        write_csv(path, changed)
        receipt["files"] = state.files(path.parent)
        write_json(marker, dict(receipt, checksum=digest(receipt)))
        with pytest.raises(ValueError):
            paths_selection.select([root], "passage")
