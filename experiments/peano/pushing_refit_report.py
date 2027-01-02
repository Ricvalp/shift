"""Re-score the 512-step students and archived controls on the original handoffs."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.pushing_horizons.design import check_groups
from rechunk.io import read_json, write_csv, write_text
from rechunk.recovery import telemetry
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.pushing import DT

from . import pushing, pushing_windows
from . import pushing_report as report

OLD = "Constrained PATCH (128)"
NEW = "Constrained PATCH (512)"
BASELINE = "CCIL-MS"
BC = "Continued BC"
CONTROLS = (BASELINE, OLD, "PATCH", BC)


def _paths(root, config, cells):
    """Only changed 512-step students have a new directory."""
    parent = Path(config["parent_from"])
    expected = {(s, r) for s in config["seeds"] for r in config["pulses_mm"]}
    if cells.keys() != expected:
        raise ValueError("Incomplete fit and radius grid")
    tasks = next(s["tasks"] for s in pushing.graph(config) if s["name"] == "student")
    paths = {}
    for task in tasks:
        seed, radius, name = task["seed"], task.get("pulse_mm"), task["policy"]
        if name == "Constrained PATCH":
            source = root if cells[seed, radius]["added"] else parent
            paths[seed, radius, NEW] = source / task["id"]
            name = OLD
        if name in CONTROLS:
            paths[seed, radius, name] = parent / task["id"]
    return paths


def _check_cell(root, paths, cell):
    """The new policy consumes the frozen rows in precisely the same order as CCIL-MS."""
    seed, radius = cell["seed"], cell["pulse_mm"]
    ids, added = cell["ids"], cell["added"]
    old = paths[seed, radius, OLD]
    new = paths[seed, radius, NEW]
    shot = paths[seed, radius, BASELINE]
    before = read_json(old / "cohort.json")["ids"]
    if (
        not ids
        or ids != sorted(set(before).union(added))
        or before != sorted(set(before))
        or len(before) + len(added) != len(ids)
        or read_json(new / "cohort.json")["ids"] != ids
        or read_json(shot / "cohort.json")["ids"] != ids
    ):
        raise ValueError(f"Unpaired training IDs for seed {seed}, radius {radius}")
    frozen = root / "prepare" / f"s{seed}" / f"r{radius:03d}.npz"
    with (
        np.load(frozen, allow_pickle=False) as expected,
        np.load(new / "windows.npz", allow_pickle=False) as saved,
        np.load(shot / "windows.npz", allow_pickle=False) as other,
    ):
        if (
            not np.array_equal(expected["ids"], ids)
            or any(not np.array_equal(saved[k], expected[k]) for k in ("ids", "x", "u"))
            or not np.array_equal(other["ids"], ids)
            or not np.array_equal(saved["x"], other["x"])
        ):
            raise ValueError(f"Changed training examples for seed {seed}, radius {radius}")


def _one_seed(root, cfg, config, seed, paths, cells, tables):
    base = Path(config["parent_from"]) / pushing.base_id(seed)
    groups = read_json(base / "handoffs.json")
    check_groups(groups, cfg)
    with np.load(base / "data.npz", allow_pickle=False) as data:
        expert, goal = data["x"][0], data["goal"]

    def evaluate(radius, name, *, reuse=None):
        folder = paths[seed, radius, name]
        policy = "Constrained PATCH" if name in (OLD, NEW) else name
        cohort = read_json(folder / "cohort.json")
        ids = cohort["ids"]
        expected = {"policy": policy, "ids": ids, "fallback": False}
        if radius is not None:
            expected["pulse_mm"] = radius
        if cohort != expected or bool(ids) != (radius is not None):
            raise ValueError(f"Wrong or fallback policy at {folder}")
        # A cell with zero additions contributes exactly zero to the paired
        # budget difference. Use the same evaluation for both budget labels.
        added = cells[seed, radius]["added"] if name == NEW else []
        scores = reuse
        if scores is None:
            scores = report._scores(
                folder, policy, groups, expert, goal, len(ids), False, pulse_mm=radius
            )
        key = {"seed": seed, "pulse_mm": radius, "policy": name}
        source = "refit" if added else "parent"
        tables["provenance"].append(
            dict(**key, source=source, folder=str(folder), labels=len(ids), added_ids=added)
        )
        for split, values in scores.items():
            tables["seeds"].append(
                dict(
                    **key,
                    kind="shared" if name == BC else "exact",
                    B=0 if name == BC else 16,
                    geometry="standard",
                    source=source,
                    split=split,
                    fallback=False,
                    labels=len(ids),
                    trials=len(values["success"]),
                    **{k: float(np.mean(v)) for k, v in values.items()},
                )
            )
        return scores

    shared = evaluate(None, BC)
    for radius in config["pulses_mm"]:
        _check_cell(root, paths, cells[seed, radius])
        results = {BC: shared}
        for name in (BASELINE, OLD, "PATCH"):
            results[name] = evaluate(radius, name)
        reuse = None if cells[seed, radius]["added"] else results[OLD]
        results[NEW] = evaluate(radius, NEW, reuse=reuse)
        key = {"seed": seed, "kind": "exact", "B": 16, "geometry": "standard", "pulse_mm": radius}
        for name in CONTROLS:
            report._compare(
                tables["paired"], key, NEW, results[NEW], False, (name, results[name], False)
            )


def _motion_seed(config, cells):
    # Choose before looking at outcomes. Prefer a single fit retrained at every radius.
    def priority(seed):
        changed = sum(bool(cells[seed, r]["added"]) for r in config["pulses_mm"])
        return -changed, seed

    return min(config["seeds"], key=priority)


def _movies(config, paths, seed, logger):
    group, i, expert, goal = pushing_windows.contact_trial(Path(config["parent_from"]), seed)
    for radius in config["pulses_mm"]:
        tracks = {"Expert": expert}
        for name in (OLD, NEW, BASELINE):
            folder = paths[seed, radius, name]
            with np.load(folder / f"eval-{group}.npz", allow_pickle=False) as clip:
                tracks[name] = clip["x"][i]
        logger.movie(f"contact-r{radius:03d}-s{seed}", tracks, goal=goal, dt=DT)


def _text(tables, seed):
    policies = [r for r in tables["provenance"] if r["policy"] == NEW]
    refits = sum(r["source"] == "refit" for r in policies)
    labels = sum(len(r["added_ids"]) for r in policies)
    lines = [
        "# Planar pushing · Policy success after bounded retries",
        "",
        (
            "One demonstration, exact dynamics, 16 commands and four actions per replan. "
            "The 128 and 512 limits apply to the bounded teacher's integration steps. "
            f"Adding {labels} labels changed {refits} of {len(policies)} training pools. "
            "Unchanged pools reuse the original policy and trials. All controls are archived. "
            "The 512-step policy and CCIL-MS use the same training starts."
        ),
        "",
        (
            "The primary comparison is final controlled success against CCIL-MS at each radius. "
            "Success requires the T to finish within 2 cm and 0.15 rad of the goal. "
            "Any-frame success is secondary. Continued BC is shared across radii."
        ),
        "",
        "| Radius (mm/s) | Policy | Final % | Any % | Fits | Trials per fit |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in tables["summary"]:
        if row["split"] == "controlled":
            lines.append(
                f"| {row['pulse_mm'] or '—'} | {row['policy']} | {row['final_success_pct']:.2f} | "
                f"{row['success_pct']:.2f} | {row['fits']} | {row['trials_per_fit']} |"
            )
    lines.extend(
        [
            "",
            "## Constrained PATCH (512) minus each control",
            "",
            (
                "Differences in percentage points use paired trials within each fit. "
                "Descriptive 95% Student t intervals use the fit differences with equal weight. "
                "All radii reuse the same development handoffs and reference."
            ),
            "",
            "| Radius (mm/s) | Control | Final (pp) | 95% interval | Any (pp) |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for row in tables["deltas"]:
        if row["split"] == "controlled":
            ci = "—"
            if row["fits"] >= 2:
                ci = f"[{row['delta_final_success_lo']:+.2f}, {row['delta_final_success_hi']:+.2f}]"
            lines.append(
                f"| {row['pulse_mm']} | {row['comparator']} | "
                f"{row['delta_final_success_pp']:+.2f} | {ci} | {row['delta_success_pp']:+.2f} |"
            )
    lines.extend(
        [
            "",
            (
                "[Summary](summary.csv) · [Paired differences](deltas.csv) · "
                "[Per fit](seeds.csv) · [Paired trials per fit](paired.csv) · "
                "[Policy sources and new IDs](provenance.csv)"
            ),
            "",
            (
                "Per-fit tables use fractions. Natural handoffs and nominal resets are separate. "
                f"[Contact replays](motion.html) use fit {seed}, selected for the most changed "
                "radii with ties broken by lowest seed, first draw, zero x and largest positive y."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root, config, task):
    out = root / task["id"]
    cfg = pushing.settings(config)
    selection = read_json(root / "prepare" / "selection.json")["cells"]
    cells = {(c["seed"], c["pulse_mm"]): c for c in selection}
    if len(cells) != len(selection):
        raise ValueError("Duplicate fit and radius")
    paths = _paths(root, config, cells)
    motion_seed = _motion_seed(config, cells)
    tables = defaultdict(list)
    for seed in config["seeds"]:
        _one_seed(root, cfg, config, seed, paths, cells, tables)
    tables["summary"] = list(report._summary(tables["seeds"], config["seeds"]))
    tables["deltas"] = list(report._summary(tables["paired"], config["seeds"], True))
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    write_text(out / "report.md", _text(tables, motion_seed))
    group = pushing.tracking_group(config)
    info = {
        "run_name": f"constrained-patch-refit-{config['run_id'][:12]}",
        "cells": {"report": {"kind": "report"}},
        "cfg": cfg,
        "seeds": config["seeds"],
        "profile": config["profile"],
        "settings": config,
    }
    (out / "metrics.jsonl").unlink(missing_ok=True)
    with telemetry.session(config["wandb"], "pushing", out, group, "report", info) as logger:
        for name in ("summary", "deltas"):
            for row in tables[name]:
                if row["split"] == "controlled":
                    scope = f"r{row['pulse_mm']:03d}" if row["pulse_mm"] else "shared"
                    code = f"{name}/{scope}/{row['policy']}"
                    if "comparator" in row:
                        code += "-vs-" + row["comparator"]
                    logger.metrics(code, row)
        _movies(config, paths, motion_seed, logger)
        write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))
