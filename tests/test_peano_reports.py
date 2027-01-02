"""Artificial tables and arrays only. No inference, physics, or connections."""

import csv
import json
from itertools import product

import numpy as np
import pytest

from experiments.peano import pushing, pushing_report, pushing_windows
from rechunk.artifacts import Journal
from rechunk.io import write_csv, write_json


def _groups(cfg):
    draws = range(cfg["repeats"])
    state = [0.0] * 8

    def rows(kind, phase):
        return [{"type": kind, "phase": phase, "state": state, "draw": i} for i in draws]

    groups = [["nominal", 0, rows("nominal", "reset")]]
    for phase, t in cfg["phases"].items():
        grid = [
            dict(row, dx=x, dy=y)
            for x, y in product(cfg["offsets"], cfg.get("offsets_y", cfg["offsets"]))
            for row in rows("controlled", phase)
        ]
        if "offsets_y" in cfg:
            grid.extend(dict(row, dx=0, dy=0) for row in rows("zero", phase))
        groups.append([phase, t + 4, grid + rows("natural", phase)])
    return groups


def test_fresh_grid_denominator_and_separate_zero():
    cfg = pushing.settings(
        {
            "study": "pushing",
            "profile": "full",
            "seeds": [4321],
            "kinds": ["exact"],
            "confirm": True,
        }
    )
    groups = _groups(cfg)
    pushing_report.check_groups(groups, cfg)
    rows = [r for _, _, entries in groups for r in entries]
    fresh = [r for r in rows if r["type"] == "controlled"]
    assert len(fresh) == 1176 and all(r["dy"] for r in fresh)
    assert sum(r["type"] == "zero" for r in rows) == 24
    groups[-1][-1].pop(-9)
    with pytest.raises(ValueError, match="handoff"):
        pushing_report.check_groups(groups, cfg)


def _fake_result(tmp_path, **options):
    config = {
        "study": "pushing",
        "seeds": [1],
        "profile": "pilot",
        "horizons": [8],
        "geometries": ["rotation"],
        "kinds": ["exact"],
        "shards": 1,
        "run_id": "fictional",
        "wandb": "disabled",
        "confirm": False,
        **options,
    }
    groups = _groups(pushing.settings(config))
    spec = {"id": 0, "time": 4, "condition": "natural"}
    for seed in config["seeds"]:
        base = tmp_path / pushing.base_id(seed)
        base.mkdir(parents=True)
        np.savez(
            base / "data.npz", x=np.zeros((1, 97, 8)), u=np.zeros((1, 96, 2)), goal=np.zeros(3)
        )
        write_json(base / "handoffs.json", groups)
        write_json(base / "proposals.json", [spec])
    stages = {s["name"]: s["tasks"] for s in pushing.graph(config)}
    audit = dict(
        **spec,
        accepted=True,
        reason="ok",
        improved_at_k=False,
        helped=True,
        model_calls=1,
        derivative_calls=1,
        solver_seconds=0.1,
        handoff_benefit=0,
        end_benefit=1,
        handoff_translation_benefit_m=0,
        end_translation_benefit_m=0,
        handoff_rotation_benefit_rad=0,
        end_rotation_benefit_rad=0,
    )
    for task in stages["teacher"]:
        write_csv(tmp_path / task["id"] / "physical.csv", [dict(audit, method=task["method"])])
        if config.get("intermediate"):
            journal = Journal(tmp_path / task["id"] / "candidates.jsonl")
            label = dict(
                **spec,
                method=task["method"],
                geometry="standard",
                accepted=True,
                actions=np.zeros((16, 2)),
                query=np.zeros(8),
                replan_query=np.ones(8),
                endpoint_error=0,
                extended_suffix_error=0,
            )
            journal.get(task["method"] + "-0", lambda label=label: label)
    paths = {}
    for task in stages["student"]:
        folder = tmp_path / task["id"]
        name = task["policy"]
        paths[name] = folder
        ids = [] if name in ("Base", "Continued BC") else [0]
        mode = task.get("supervision")
        cohort = {"policy": name, "ids": ids, "fallback": False}
        if mode:
            cohort.update(supervision=mode, windows=2)
        write_json(folder / "cohort.json", cohort)
        if mode:
            lag = 4 if mode == "intermediate" else 0
            np.savez(
                folder / "windows.npz",
                ids=[0, 0],
                q=[8, 8 + lag],
                x=np.array([np.zeros(8), np.full(8, lag / 4)]),
                u=np.zeros((2, 16, 2)),
            )
        events = []
        for j, (_, q, rows) in enumerate(groups):
            x = np.zeros((len(rows), 97 - q, 8))
            missed = name == "Shooting" and task["B"] == 8
            if mode:
                missed = name == "ReCHUNK" and mode == "repeat" and task["seed"] == 1
            if missed:
                x[:, -1, 4] = 0.25
            np.savez(
                folder / f"eval-{j}.npz", x=x, u=np.zeros((len(rows), 96 - q, 2)), goal=np.zeros(3)
            )
            for i, row in enumerate(rows):
                events.append(
                    dict(
                        row,
                        group=j,
                        row=i,
                        handoff_step=q,
                        policy=name,
                        **({"supervision": mode} if mode else {}),
                        success=True,
                        final_success=not missed,
                        distinct_labels=len(ids),
                        fallback=False,
                    )
                )
        write_csv(folder / "evaluation.csv", events)
    return config, stages["report"][0], paths


def _read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_paired_supervision_summary_and_tracking(tmp_path, monkeypatch):
    from rechunk.recovery import gallery, telemetry

    cfg, task, paths = _fake_result(
        tmp_path, seeds=[1, 2], intermediate=True, geometries=["standard"], horizons=[16]
    )
    clips = {}
    monkeypatch.setattr(
        telemetry.Logger, "movie", lambda self, key, tracks, **kw: clips.update({key: tracks})
    )
    monkeypatch.setattr(gallery, "write_gallery", lambda *args: None)
    pushing_report.run(tmp_path, cfg, task)
    assert len(clips["contact-exact-b16-s1"]) == 5
    out = tmp_path / "report"

    def controlled(file):
        return [r for r in _read(out / file) if r["split"] == "controlled"]

    assert len(controlled("summary.csv")) == 20
    rows = controlled("deltas.csv")
    assert {
        r["supervision"]: float(r["delta_final_success_pp"])
        for r in rows
        if r["comparator"] == "Shooting"
    } == {"repeat": -50, "intermediate": 0}
    effects = {(r["pool"], r["effect"]): r for r in controlled("effects.csv")}
    assert len(effects) == 6
    assert float(effects["all", "interaction"]["delta_final_success_pp"]) == 50
    assert float(effects["matched", "interaction"]["delta_final_success_pp"]) == 0
    assert float(effects["all", "CCIL-MS"]["delta_final_success_pp"]) == 0
    assert len(controlled("effects_by_seed.csv")) == 12
    assert len(_read(out / "eligibility.csv")) == 8
    log = (out / "metrics.jsonl").read_text().splitlines()
    keys = [k for record in log for k in json.loads(record)]
    assert len(set(keys)) == len(keys)
    assert "effects/exact/b16/all/interaction/delta_final_success_pp" in keys
    assert "eligibility/exact/b16/shooting/s2/extended_suffix_rejections" in keys
    assert "summary/exact/b16/standard/ReCHUNK/intermediate/fits" in keys
    assert "summary/exact/b16/standard/ReCHUNK/repeat/fits" in keys
    # A shifted row with the expert state substituted for the teacher state is invalid.
    path = paths["ReCHUNK"] / "windows.npz"
    with np.load(path) as archive:
        arrays = dict(archive)
    arrays["x"][:] = 0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Misaligned"):
        pushing_report.run(tmp_path, cfg, task)


def test_effects_exclude_incomplete_four_way_comparisons():
    rows = [
        {
            "seed": 1,
            "kind": "exact",
            "B": 16,
            "geometry": "standard",
            "split": "controlled",
            "trials": 12,
            "supervision": mode,
            "policy": name,
            "labels": 0 if name == "Shooting" else 2,
            "success": 1.0,
            "final_success": 0.25,
            "fallback": name == "Shooting",
        }
        for name in ("ReCHUNK", "Shooting", "Matched PATCH", "Matched shooting")
        for mode in pushing.WINDOWS
    ]
    effects = list(pushing_windows.effects(rows))
    assert [r["fallback"] for r in effects] == [False, True, True, False, False, False]
    with pytest.raises(ValueError, match="Incomplete"):
        list(pushing_windows.effects(rows[:-1]))
    with pytest.raises(ValueError, match="Repeated"):
        list(pushing_windows.effects(rows + rows))
    rows[0]["labels"] = 1
    with pytest.raises(ValueError, match="cohort"):
        list(pushing_windows.effects(rows))


def test_scores_paired_by_trial_and_seed(tmp_path):
    cfg, task, _ = _fake_result(tmp_path)
    pushing_report.run(tmp_path, cfg, task)
    tables = tmp_path / "report"
    rows = [r for r in _read(tables / "deltas.csv") if r["comparator"] == "Shooting"]
    assert {r["split"] for r in rows} >= {"nominal", "natural", "approach", "rotation", "contact"}
    (primary,) = (r for r in rows if r["split"] == "controlled")
    assert primary["geometry"] == "rotation"
    assert primary["trials_per_fit"] == "81"
    assert float(primary["delta_final_success_pp"]) == 100
    assert float(primary["delta_success_pp"]) == 0
    assert "delta_final_success_lo" not in primary
    assert "CCIL-MS" in (tables / "report.md").read_text()


def test_teacher_tracking_preserves_seeds_and_policy_summary_averages_them(tmp_path):
    cfg, task, _ = _fake_result(tmp_path, seeds=[1, 2])
    pushing_report.run(tmp_path, cfg, task)
    log = tmp_path / "report/metrics.jsonl"
    records = [json.loads(line) for line in log.read_text().splitlines()]
    keys = [k for record in records for k in record]
    assert len(keys) == len(set(keys))
    values = {k: v for record in records for k, v in record.items()}
    for seed, pool in product((1, 2), ("all", "matched")):
        assert values[f"teacher/exact/b8/rotation/{pool}/s{seed}/seed"] == seed
    assert values["summary/exact/b8/rotation/ReCHUNK/fits"] == 2


def test_confirmation_compares_both_shooting_lengths_on_the_same_trials(tmp_path):
    cfg, task, _ = _fake_result(tmp_path, profile="full", confirm=True, shooting_horizon=16)
    pushing_report.run(tmp_path, cfg, task)
    rows = [
        r
        for r in _read(tmp_path / "report/deltas.csv")
        if r["policy"] == "ReCHUNK" and r["geometry"] == "rotation" and r["split"] == "controlled"
    ]
    assert {r["trials_per_fit"] for r in rows} == {"1176"}
    rates = {r["comparator"]: float(r["delta_final_success_pp"]) for r in rows}
    assert rates["Shooting"] == 100
    assert rates["Shooting B=16"] == 0
    assert rates["Standard PATCH"] == 0


@pytest.mark.parametrize("file", ["cohort.json", "evaluation.csv"])
def test_changed_cohort_or_final_success_detected(tmp_path, file):
    cfg, task, paths = _fake_result(tmp_path)
    p = paths["Shooting"] / file
    if file.endswith("csv"):
        events = _read(p)
        events[0]["final_success"] = True
        write_csv(p, events)
    else:
        write_json(p, {"policy": "Shooting", "ids": [], "fallback": True})
    with pytest.raises(ValueError, match="training cohort|Inconsistent evaluation"):
        pushing_report.run(tmp_path, cfg, task)


def test_summary_uses_paired_fits_and_checks_missing_fit():
    rows = [
        {
            "kind": "exact",
            "B": 8,
            "geometry": "standard",
            "policy": "ReCHUNK",
            "split": "controlled",
            "comparator": "Shooting",
            "fallback": False,
            "trials": 81,
            "seed": i,
            "delta_final_success": 0.1 * i,
            "delta_success": 0,
        }
        for i in range(1, 4)
    ]
    (row,) = pushing_report._summary(rows, [1, 2, 3], True)
    assert row["delta_final_success_pp"] == pytest.approx(20)
    assert row["fallbacks"] == 0
    assert row["delta_final_success_hi"] == pytest.approx(20 + 4.30265273 * 10 / np.sqrt(3))
    with pytest.raises(ValueError, match="Unpaired"):
        list(pushing_report._summary(rows, [1, 2, 4], True))
    rows[0]["fallback"] = True
    (row,) = pushing_report._summary(rows, [1, 2, 3], True)
    assert row["fits"] == 2 and row["excluded_seeds"] == [1]
    assert row["delta_final_success_pp"] == pytest.approx(25)
    assert row["operational_delta_final_success_pp"] == pytest.approx(20)
    (row,) = pushing_report._summary(rows[:1], [1], True)
    assert row["fits"] == 0 and row["delta_final_success_pp"] is None
    assert "0/1" in pushing_report._text(
        {"profile": "pilot", "seeds": [1], "confirm": False}, [], [row]
    )


def _invented_bounds_archive(root):
    """Populate only files consumed by the constrained report. No plant or policy."""
    from experiments.peano import pushing_bounds as bounds
    from experiments.peano.pushing_coverage import BENEFITS
    from rechunk.io import digest

    config = {
        "study": "pushing",
        "profile": "pilot",
        "seeds": [1, 2],
        "kinds": ["exact"],
        "geometries": ["standard"],
        "horizons": [16],
        "shards": 1,
        "wandb": "disabled",
        "run_id": "fictional",
        "pulses_mm": list(bounds.PULSES),
    }
    cfg = pushing.settings(config)
    groups = _groups(cfg)
    stages = {s["name"]: s["tasks"] for s in pushing.graph(config)}
    for seed in config["seeds"]:
        base = root / pushing.base_id(seed)
        base.mkdir(parents=True)
        np.savez(
            base / "data.npz", x=np.zeros((1, 97, 8)), u=np.zeros((1, 96, 2)), goal=np.zeros(3)
        )
        write_json(base / "handoffs.json", groups)
        for radius in bounds.PULSES:
            bank = []
            for t, draw, condition in product(
                cfg["train_times"], range(cfg["draws"]), ("natural", "assisted")
            ):
                u = np.zeros((4, 2))
                if condition == "assisted":
                    u[:, 0] = radius / 2000
                bank.append(
                    dict(
                        id=len(bank), time=t, draw=draw, condition=condition, requested=u, prefix=u
                    )
                )
            write_json(base / bounds.bank_name(radius), bank)
            for task in stages["teacher"]:
                if task["seed"] != seed or task["pulse_mm"] != radius:
                    continue
                method = task["method"]
                folder = root / task["id"]
                journal = Journal(folder / "candidates.jsonl")
                audits = []
                for item in bank:
                    assisted = item["condition"] == "assisted"
                    retry = assisted and method == "constrained"
                    # At 80 mm/s seed 2 has no shooting labels, so shared and
                    # equal-count pools must also have empty-pool fallbacks.
                    empty = radius == 80 and seed == 2 and method == "shooting"
                    ok = not empty and (not assisted or method != "lift")
                    fields = dict(
                        id=item["id"],
                        time=item["time"],
                        condition=item["condition"],
                        pulse_mm=radius,
                        method=method,
                        accepted=ok,
                        proposal_digest=digest((radius, item)),
                        reason="ok" if ok else "bounds",
                    )
                    label = dict(
                        **fields,
                        geometry="standard",
                        query=np.full(8, item["id"]),
                        actions=np.zeros((16, 2)),
                        diagnostics=dict(bounded_attempted=retry, active_bounds=0, active_tol=1e-8),
                        endpoint_error=0,
                    )
                    journal.get(f"{method}-{item['id']}", lambda label=label: label)
                    audits.append(
                        dict(
                            **fields,
                            solver_seconds=1,
                            model_calls=1,
                            derivative_calls=1,
                            bounded_attempted=retry,
                            active_bounds=0,
                            improved_at_k=ok,
                            helped=ok,
                            **{k: int(ok) for k in BENEFITS},
                        )
                    )
                write_csv(folder / "physical.csv", audits)

        for task in stages["student"]:
            if task["seed"] != seed:
                continue
            folder, name = root / task["id"], task["policy"]
            radius = task.get("pulse_mm")
            ids = []
            if radius:
                accepted = {
                    "lift": set(range(0, 24, 2)),
                    "constrained": set(range(24)),
                    "shooting": set() if seed == 2 and radius == 80 else set(range(24)),
                }
                ids = bounds.select_ids(task, {m: accepted[m] for m in bounds.POOLS[name][1]})
            fallback = bool(radius and not ids)
            cohort = dict(policy=name, ids=ids, fallback=fallback)
            if radius:
                cohort["pulse_mm"] = radius
            write_json(folder / "cohort.json", cohort)
            if ids:
                np.savez(
                    folder / "windows.npz",
                    ids=ids,
                    x=np.repeat(np.array(ids)[:, None], 8, 1),
                    u=np.zeros((len(ids), 16, 2)),
                )
            events = []
            for group, (_, q, rows) in enumerate(groups):
                states = np.zeros((len(rows), 97 - q, 8))
                miss = name == "Constrained PATCH" and radius == 50 and seed == 2
                if miss:
                    states[:, -1, 4] = 0.25
                np.savez(
                    folder / f"eval-{group}.npz",
                    x=states,
                    u=np.zeros((len(rows), 96 - q, 2)),
                    goal=np.zeros(3),
                )
                for i, row in enumerate(rows):
                    events.append(
                        dict(
                            row,
                            group=group,
                            row=i,
                            handoff_step=q,
                            policy=name,
                            **({"pulse_mm": radius} if radius else {}),
                            success=True,
                            final_success=not miss,
                            distinct_labels=len(ids),
                            fallback=fallback,
                        )
                    )
            write_csv(folder / "evaluation.csv", events)
    return config, stages


def test_constrained_report_verifies_all_radii_and_pairs(tmp_path, monkeypatch):
    from experiments.peano import pushing_bounds_report as report
    from rechunk.recovery import telemetry

    config, stages = _invented_bounds_archive(tmp_path)
    task = stages["report"][0]
    clips = {}
    monkeypatch.setattr(
        telemetry.Logger, "movie", lambda self, key, tracks, **kw: clips.update({key: tracks})
    )
    monkeypatch.setattr(report, "write_gallery", lambda *a: None)
    pushing_report.run(tmp_path, config, task)
    out = tmp_path / "report"
    assert set(clips) == {"contact-r025-s1", "contact-r050-s1", "contact-r080-s1"}
    assert all(len(tracks) == 4 for tracks in clips.values())
    assert len(_read(out / "pulses.csv")) == 6
    assert len(_read(out / "coverage.csv")) == 54
    assert len(_read(out / "overlap.csv")) == 54
    assert len([r for r in _read(out / "summary.csv") if r["split"] == "controlled"]) == 32
    deltas = {
        (r["pulse_mm"], r["policy"], r["comparator"]): r
        for r in _read(out / "deltas.csv")
        if r["split"] == "controlled"
    }
    assert len(deltas) == 39
    for comparator in ("CCIL-MS", "PATCH", "Continued BC", "Constrained PATCH at 25 mm/s"):
        row = deltas["50", "Constrained PATCH", comparator]
        assert float(row["delta_final_success_pp"]) == -50
        assert float(row["delta_success_pp"]) == 0
    assert deltas["80", "Constrained PATCH", "CCIL-MS"]["excluded_seeds"] == "[2]"
    assert deltas["80", "Equal Constrained PATCH", "Equal PATCH"]["fits"] == "1"
    assert deltas["80", "Constrained PATCH", "PATCH"]["fits"] == "2"
    assert "| 50 | Constrained PATCH | 24 / 24 | 24 / 24 | 0 |" in (out / "report.md").read_text()
    keys = [
        k for line in (out / "metrics.jsonl").read_text().splitlines() for k in json.loads(line)
    ]
    assert len(keys) == len(set(keys))
    assert "coverage/r050/s2/assisted/constrained/bounded_accepted" in keys

    folder = next(tmp_path / t["id"] for t in stages["student"] if t["policy"] == "PATCH")
    trials = _read(folder / "evaluation.csv")
    radius = trials[0]["pulse_mm"]
    trials[0]["pulse_mm"] = "999"
    write_csv(folder / "evaluation.csv", trials)
    with pytest.raises(ValueError, match="Inconsistent evaluation"):
        pushing_report.run(tmp_path, config, task)
    trials[0]["pulse_mm"] = radius
    write_csv(folder / "evaluation.csv", trials)
    with np.load(folder / "windows.npz") as f:
        rows = dict(f)
    rows["u"][0, -1, 1] = 0.02
    np.savez(folder / "windows.npz", **rows)
    with pytest.raises(ValueError, match="Changed training examples"):
        pushing_report.run(tmp_path, config, task)
    folder = tmp_path / stages["teacher"][0]["id"]
    audit = _read(folder / "physical.csv")
    audit[1]["reason"] = "endpoint"
    write_csv(folder / "physical.csv", audit)
    with pytest.raises(ValueError, match="Audit differs"):
        pushing_report.run(tmp_path, config, task)
