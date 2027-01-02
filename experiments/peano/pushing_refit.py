"""Refit the full-bank constrained PATCH students changed by the 512-step retry.

The original study owns the base policies, controls and handoffs. The retry
owns the replacement labels. Only the CPU preparation job assembles inputs.
"""

from collections import defaultdict
from pathlib import Path
from shutil import copyfile

from rechunk.io import atomic, digest, read_json, sha256, write_json

from . import design, pushing, pushing_bounds, pushing_retry, state

CAP = 512


def configuration(args):
    pushing_retry.check_followup(args, "--refit-from")
    retry = args.refit_from.resolve()
    plan = state.load(retry)
    source = plan["config"]
    if "retry_from" not in source or source["caps"] != [128, CAP, 2048]:
        raise ValueError("--refit-from requires the completed constrained pushing retry")
    parent = Path(source["retry_from"]).resolve()
    if args.action == "submit":
        for path in (parent, retry):
            pushing_retry.check_output(path, args.out)
    original = state.load(parent, source["parent_run_id"])
    if args.partition != original["slurm"]["gpu_partition"]:
        raise ValueError("Use the original GPU partition for paired policy training")
    # The retry changed label generation only. Its core includes the same FM
    # trainer, sampler and evaluation code as the original constrained study.
    software = design.software()
    if software["core"] != plan["software"]["core"]:
        raise ValueError("Restore the retry's rechunk code before refitting the policies")
    for package in ("python", "numpy", "torch", "scipy"):
        if software["dependencies"][package] != original["software"]["dependencies"][package]:
            raise ValueError(f"Different {package} version from the original policy study")
    return dict(
        original["config"],
        parent_from=str(parent),
        parent_run_id=original["run_id"],
        refit_from=str(retry),
        retry_run_id=plan["run_id"],
        retry_receipt=read_json(state.marker(retry, "report"))["checksum"],
        bounded_max_steps=CAP,
        project=args.project,
        wandb=args.wandb,
    )


def _sources(config, *, full):
    retry = Path(config["refit_from"])
    plan = state.load(retry, config["retry_run_id"])
    if (
        config["bounded_max_steps"] != CAP
        or Path(plan["config"]["retry_from"]).resolve() != Path(config["parent_from"])
        or plan["config"]["parent_run_id"] != config["parent_run_id"]
    ):
        raise ValueError("Changed source study or integration budget")
    original, cases, baseline = pushing_retry._source(plan["config"], verify_files=full)
    if plan["stages"] != pushing_retry._stages(cases):
        raise ValueError("Retry graph does not cover the original capped cases")
    receipts = state.verify(retry, plan, full=full, require_all=True)
    if receipts["report"] != config["retry_receipt"]:
        raise ValueError("Changed retry completion receipt")
    if sum(r["attempted"] - r["accepted"] for r in baseline) != len(cases):
        raise ValueError("The original bank has rejections unrelated to the bounded step limit")
    if not full:
        # Planning checks only the small retry decisions it actually reads.
        state.verify(retry, plan, keys=[pushing_retry._path(CAP, c) for c in cases])
    for case in cases:
        row = read_json(retry / pushing_retry._path(CAP, case) / "decision.json")
        if (
            row["case"] != case
            or row["cap"] != CAP
            or row["executed"] is not True
            or row["label"]["accepted"] is not True
        ):
            raise ValueError("This comparison requires full coverage at 512 steps")
    return original, cases


def _stages(original, cases):
    added = defaultdict(list)
    for case in cases:
        added[case["seed"], case["pulse_mm"]].append(case["id"])
    jobs = []
    students = next(s["tasks"] for s in original["stages"] if s["name"] == "student")
    for task in students:
        if task["policy"] != pushing_bounds.PRIMARY["constrained"]:
            continue
        ids = added.pop((task["seed"], task["pulse_mm"]), [])
        if ids:
            jobs.append(dict(task, depends=["prepare"], added=sorted(ids)))
    if added or not jobs:
        raise ValueError("No matching primary constrained PATCH student for retry inputs")
    prepare = {"stage": "prepare", "id": "prepare", "depends": []}
    report = {"stage": "report", "id": "report", "depends": ["prepare", *(j["id"] for j in jobs)]}
    return [
        {"name": "prepare", "gpu": False, "after": [], "tasks": [prepare]},
        {"name": "student", "gpu": True, "after": ["prepare"], "tasks": jobs},
        {"name": "report", "gpu": False, "after": ["student"], "tasks": [report]},
    ]


def graph(config):
    return _stages(*_sources(config, full=False))


def _training_rng(path, cfg):
    """Fingerprint the actual post-training random stream, including its position."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    last = ckpt["curve"][-1]
    steps = cfg["post_steps"]
    examples = steps * cfg["policy_batch"]
    if (
        ckpt["step"] != steps
        or last["step"] != steps
        or last["examples"] != examples
        or last["added_examples"] != examples // 2
    ):
        raise ValueError(f"Different post-training budget in {path}")
    return digest(ckpt["rng"])


def _prepare(root, config, task, original, cases):
    from . import pushing_refit_data

    parent, retry = Path(config["parent_from"]), Path(config["refit_from"])
    out = root / task["id"]
    cells = pushing_refit_data.freeze(parent, retry, original, cases, out)
    cfg = pushing.settings(original["config"])
    # Make the GPU stage independent of both external directories. Preserve
    # exact bytes and include every training input in the preparation receipt.
    for seed in config["seeds"]:
        key = pushing.base_id(seed)
        hashes = read_json(state.marker(parent, key))["files"]
        banks = [pushing_bounds.bank_name(r) for r in config["pulses_mm"]]
        for name in ("data.npz", "policy.pt", "handoffs.json", *banks):
            with atomic(out / key / name) as tmp:
                copyfile(parent / key / name, tmp)
                if sha256(tmp) != hashes[name]:
                    raise ValueError(f"Changed base input at {key}/{name}")

    students = next(s["tasks"] for s in original["stages"] if s["name"] == "student")
    checkpoints = {
        (t["seed"], t["pulse_mm"], t["method"]): parent / t["id"] / "policy.pt"
        for t in students
        if t["policy"] in pushing_bounds.PRIMARY.values()
    }
    for cell in cells:
        key = cell["seed"], cell["pulse_mm"]
        cell["ccil_rng"] = _training_rng(checkpoints[*key, "shooting"], cfg)
        if not cell["added"]:
            previous = _training_rng(checkpoints[*key, "constrained"], cfg)
            if previous != cell["ccil_rng"]:
                raise ValueError(f"Unpaired training stream for unchanged student {key}")
    write_json(
        out / "selection.json",
        {
            "parent_run_id": config["parent_run_id"],
            "retry_run_id": config["retry_run_id"],
            "bounded_max_steps": CAP,
            "cells": cells,
        },
    )


def _selection(inputs, task):
    seed, radius = task["seed"], task["pulse_mm"]
    cells = read_json(inputs / "selection.json")["cells"]
    (cell,) = [r for r in cells if (r["seed"], r["pulse_mm"]) == (seed, radius)]
    if not cell["added"] or cell["added"] != task["added"]:
        raise ValueError("Unexpected refit or different recovered proposals")
    return cell


def cohort(inputs, task, bank):
    """Load unscaled frozen corrections in the same sampler order as full CCIL-MS."""
    import numpy as np

    cell = _selection(inputs, task)
    ids = [row["id"] for row in bank]
    if task["policy"] != pushing_bounds.PRIMARY["constrained"] or cell["ids"] != ids:
        raise ValueError("Unexpected policy or incomplete training bank")
    with np.load(inputs / f"s{task['seed']}/r{task['pulse_mm']:03d}.npz", allow_pickle=False) as a:
        if not np.array_equal(a["ids"], ids):
            raise ValueError("Changed proposal order in refit windows")
        return (a["x"], a["u"]), ids


def check_training(inputs, task, cfg, out):
    """The full-bank datasets differ in action targets only, so RNG use must match."""
    expected = _selection(inputs, task)["ccil_rng"]
    if _training_rng(out / "policy.pt", cfg) != expected:
        raise ValueError("Post-training RNG differs from the full CCIL-MS control")


def run(root, config, task):
    if task["stage"] == "student":
        return pushing.run(root, config, task)
    original, cases = _sources(config, full=True)
    if _stages(original, cases) != state.load(root, config["run_id"])["stages"]:
        raise ValueError("Changed refit selection since submission")
    if task["stage"] == "prepare":
        return _prepare(root, config, task, original, cases)
    if task["stage"] != "report":
        raise ValueError("Unknown refit stage")
    from . import pushing_refit_report

    pushing_refit_report.run(root, config, task)
