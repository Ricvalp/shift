"""Reconstruct the full-bank 512-step training windows from two immutable studies."""

import numpy as np

from rechunk.io import atomic, digest, read_json
from rechunk.recovery.pushing import ACTION_LIMIT

from . import pushing, pushing_jobs, pushing_retry
from . import pushing_bounds as bounds
from .pushing_bounds_report import _check_rows
from .pushing_refit import CAP
from .pushing_retry_source import ORIGINAL_CAP, step_limit


def _original(parent, config, cfg, data, bank, seed, method):
    """Reconcile the original primary policy's actual rows with its teacher journals."""
    radius = cfg["pulse_mm"]
    name = bounds.PRIMARY[method]
    task = pushing._student(
        seed, "exact", cfg["B"], "standard", method, name, config["shards"], pulse_mm=radius
    )
    folder = parent / task["id"]
    condition = read_json(folder / "condition.json")
    if condition["job"] != task or digest(condition["cfg"]) != digest(cfg):
        raise ValueError(f"Different training settings at {folder}")
    labels = pushing_jobs._labels(parent, config, task, cfg, data, bank, method)
    ids = sorted(labels)
    cohort = dict(policy=name, pulse_mm=radius, ids=ids, fallback=False)
    if not ids or read_json(folder / "cohort.json") != cohort:
        raise ValueError(f"Unexpected original cohort at {folder}")
    _check_rows(folder, ids, labels)
    return labels


def _recovered(retry, case, cfg, data, spec):
    """Use only the first retry. A later budget must never silently supply a label."""
    key = pushing_retry._case_id(case)
    frozen = read_json(retry / "prepare" / (key + ".json"))
    original = frozen["original"]
    # The source scan supplies the original journal hash for every capped case.
    if (
        frozen["case"] != case
        or digest(original) != case["label_hash"]
        or digest(frozen["cfg"]) != digest(cfg)
        or frozen["spec"] != spec
        or case["time"] != spec["time"]
        or not step_limit(original, ORIGINAL_CAP)
    ):
        raise ValueError(f"Retry inputs disagree with the original study at {key}")
    pushing_jobs._check_label(original, spec, "constrained", "standard", cfg, data)
    record = read_json(retry / pushing_retry._path(CAP, case) / "decision.json")
    label = record["label"]
    if (
        record["case"] != case
        or record["cap"] != CAP
        or record["executed"] is not True
        or label["accepted"] is not True
        or label["reason"] != "ok"
    ):
        raise ValueError(f"Missing accepted {CAP}-step correction at {key}")
    pushing_jobs._check_label(label, spec, "constrained", "standard", cfg, data)
    pushing_retry._verify_replay(original, original, label, CAP)
    diag = label["diagnostics"]
    attempts = diag["attempts"]
    if (
        [(a["stage"], a["reason"]) for a in attempts] != [("smooth", "bounds"), ("bounded", "ok")]
        or diag["bounded_failure"] is not None
        or not ORIGINAL_CAP < diag["accepted_steps"] <= CAP
        or attempts[-1]["accepted_steps"] != diag["accepted_steps"]
    ):
        raise ValueError(f"Inconsistent bounded solve at {key}")
    return label


def freeze(parent, retry, parent_plan, cases, out):
    """Insert recovered rows in proposal order, preserving the original paired sampler."""
    config = parent_plan["config"]
    cfg = pushing.settings(config)
    selection = read_json(retry / "prepare" / "selection.json")
    if (
        selection["source"] != parent_plan["run_id"]
        or selection["cases"] != cases
        or digest(selection["cfg"]) != digest(cfg)
    ):
        raise ValueError("Retry selection does not match the original run")
    remaining = {(c["seed"], c["pulse_mm"], c["id"]): c for c in cases}
    if len(remaining) != len(cases):
        raise ValueError("Duplicate retry case")

    cells = []
    for seed in config["seeds"]:
        base = parent / pushing.base_id(seed)
        with np.load(base / "data.npz", allow_pickle=False) as archive:
            data = {"u": archive["u"][:1]}
        banks = {r: read_json(base / bounds.bank_name(r)) for r in cfg["pulses_mm"]}
        for bank in banks.values():
            pushing_jobs._check_bank(bank, cfg)
        bounds.check_banks(banks, cfg["K"], ACTION_LIMIT)
        for radius, bank in banks.items():
            sub = dict(cfg, pulse_mm=radius, train_pulse=radius / 1000, geometry="standard")
            patch = _original(parent, config, sub, data, bank, seed, "constrained")
            shooting = _original(parent, config, sub, data, bank, seed, "shooting")
            ids = list(range(len(bank)))
            if sorted(shooting) != ids:
                raise ValueError(f"CCIL-MS did not cover every start at {seed}, {radius}")
            added = [i for i in ids if i not in patch]
            for i in added:
                case = remaining.pop((seed, radius, i), None)
                if case is None:
                    raise ValueError(f"Uncovered constrained PATCH start at {seed}, {radius}, {i}")
                patch[i] = _recovered(retry, case, sub, data, bank[i])
            x = np.stack([patch[i]["query"] for i in ids])
            if not np.array_equal(x, [shooting[i]["query"] for i in ids]):
                raise ValueError(f"Different teacher queries at {seed}, {radius}")
            u = np.stack([patch[i]["actions"] for i in ids])
            with atomic(out / f"s{seed}" / f"r{radius:03d}.npz") as tmp:
                np.savez_compressed(tmp, ids=ids, x=x, u=u)
            cells.append(dict(seed=seed, pulse_mm=radius, added=added, ids=ids))
    if remaining:
        raise ValueError("Retry set includes an already accepted or unknown proposal")
    return cells
