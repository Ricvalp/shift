"""One paired continuation-budget diagnostic over an immutable pushing run.

The selector is read-only. The first CPU job verifies the source and freezes
the small set of required inputs. All subsequent jobs depend on that snapshot.
"""

import math
from itertools import pairwise
from pathlib import Path

from rechunk.io import atomic, digest, read_json, write_json

from . import pushing, pushing_bounds, state
from .pushing_retry_report import CAPS


def check_output(source, out):
    source, out = source.resolve(), out.resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("Choose a new output directory separate from the source run")


def check_followup(args, flag):
    if args.study != "pushing" or args.profile != "full":
        raise ValueError(f"{flag} requires pushing --profile full")
    if any(
        (
            args.confirm,
            args.intermediate,
            args.seeds,
            args.kinds,
            args.geometries,
            args.horizons,
            args.shooting_horizon,
            args.shards is not None,
            args.data_seed is not None,
        )
    ):
        raise ValueError(
            f"{flag} must inherit all scientific settings and cases from the source run"
        )


def configuration(args):
    check_followup(args, "--retry-from")
    source = args.retry_from.resolve()
    if args.action == "submit":
        check_output(source, args.out)
    plan = state.load(source)
    receipt = read_json(state.marker(source, "report"))
    return {
        "study": "pushing",
        "profile": "full",
        "retry_from": str(source),
        "parent_run_id": plan["run_id"],
        "parent_receipt": receipt["checksum"],
        "caps": list(CAPS),
        "project": args.project,
        "wandb": args.wandb,
    }


def _source(config, *, verify_files=False):
    from .pushing_retry_source import scan

    source = Path(config["retry_from"])
    plan, cases, baseline = scan(source, verify_files=verify_files)
    if (
        config["parent_run_id"] != plan["run_id"]
        or config["parent_receipt"] != read_json(state.marker(source, "report"))["checksum"]
        or config["caps"] != list(CAPS)
    ):
        raise ValueError("The source run, its completion receipt or the retry budgets changed")
    if not cases:
        raise ValueError("No constrained corrections hit the accepted-step limit")
    return plan, cases, baseline


def _case_id(case):
    return f"s{case['seed']}/r{case['pulse_mm']:03d}/p{case['id']:03d}"


def _path(cap, case):
    return f"cap{cap}/{_case_id(case)}"


def _stages(cases):
    prep = {"stage": "prepare", "id": "prepare", "depends": []}
    stages = [{"name": "prepare", "gpu": False, "after": [], "tasks": [prep]}]
    parents = ["prepare"]
    for previous, cap in pairwise(CAPS):
        name = f"cap{cap}"
        tasks = []
        for case in cases:
            deps = ["prepare"]
            if previous != CAPS[0]:
                deps.append(_path(previous, case))
            key = _path(cap, case)
            tasks.append({"id": key, "stage": name, "cap": cap, "case": case, "depends": deps})
            parents.append(key)
        stages.append({"name": name, "gpu": False, "after": [stages[-1]["name"]], "tasks": tasks})
    report = {"stage": "report", "id": "report", "depends": parents}
    stages.append(
        {"name": "report", "gpu": False, "after": [stages[-1]["name"]], "tasks": [report]}
    )
    return stages


def graph(config):
    _, cases, _ = _source(config)
    return _stages(cases)


def _prepare(root, config, out):
    import numpy as np

    from rechunk.recovery.pushing import ACTION_LIMIT

    from . import pushing_jobs
    from .pushing_retry_source import decisions

    parent, cases, baseline = _source(config, verify_files=True)
    if _stages(cases) != state.load(root, config["run_id"])["stages"]:
        raise ValueError("Changed retry selection since submission")
    source = Path(config["retry_from"])
    cfg = pushing.settings(parent["config"])
    if (cfg["K"], cfg["H"], cfg["B"], cfg["solver"]["max_steps"]) != (4, 16, 16, CAPS[0]):
        raise ValueError("Incompatible original pushing protocol")
    teachers = {
        t["id"]: t
        for stage in parent["stages"]
        if stage["name"] == "teacher"
        for t in stage["tasks"]
        if t["method"] == "constrained"
    }
    for seed in sorted({c["seed"] for c in cases}):
        base = source / pushing.base_id(seed)
        with np.load(base / "data.npz", allow_pickle=False) as archive:
            data = {"x": archive["x"][:1], "u": archive["u"][:1], "goal": archive["goal"]}
        with atomic(out / f"s{seed}.npz") as tmp:
            np.savez_compressed(tmp, **data)
        banks = {r: read_json(base / pushing_bounds.bank_name(r)) for r in cfg["pulses_mm"]}
        for bank in banks.values():
            pushing_jobs._check_bank(bank, cfg)
        pushing_bounds.check_banks(banks, cfg["K"], ACTION_LIMIT)
        journals = {}
        for case in cases:
            if case["seed"] != seed:
                continue
            key, radius, i = case["teacher"], case["pulse_mm"], case["id"]
            task = teachers[key]
            expected = dict(cfg, geometry="standard", pulse_mm=radius, train_pulse=radius / 1000)
            if key not in journals:
                condition = read_json(source / key / "condition.json")
                if condition["job"] != task or digest(condition["cfg"]) != digest(expected):
                    raise ValueError(f"Different solver or teacher configuration at {key}")
                journals[key] = {d["id"]: d for d in decisions(source, task)}
            label = journals[key][i]
            spec = banks[radius][i]
            if (
                task["seed"] != seed
                or task["pulse_mm"] != radius
                or digest(label) != case["label_hash"]
                or spec["time"] != case["time"]
            ):
                raise ValueError(f"Mismatched original case {_case_id(case)}")
            pushing_jobs._check_label(label, spec, "constrained", "standard", expected, data)
            write_json(
                out / (_case_id(case) + ".json"),
                {"case": case, "spec": spec, "original": label, "cfg": expected},
            )
    write_json(
        out / "selection.json",
        {"cases": cases, "baseline": baseline, "source": parent["run_id"], "cfg": cfg},
    )


def _row(case, cap, label, executed):
    from .pushing_retry_source import step_limit

    diag = label["diagnostics"]
    last = diag["attempts"][-1]
    capped = step_limit(label, cap)
    reason = "step_limit" if capped else label["reason"]
    if last["reason"] == "ok":
        progress = 1.0
    elif capped:
        progress = last["detail"]["s"]
    else:
        progress = diag.get("last_accepted_s")
    cost = label["cost"]
    return {
        **{k: case[k] for k in ("seed", "pulse_mm", "id", "time")},
        "cap": cap,
        "executed": executed,
        "accepted": label["accepted"],
        "reason": reason,
        "steps": last["accepted_steps"],
        "s": progress,
        "seconds": cost["solver_seconds"],
        "model_calls": cost["model_calls"],
        "derivative_calls": cost["derivative_calls"],
        "endpoint_error": label.get("endpoint_error"),
    }


def _verify_replay(original, previous, label, cap):
    """The relaxed ceiling cannot change the path before the previous stop."""
    import numpy as np

    diag = label.get("diagnostics", {})
    if (
        diag.get("bounded_max_steps") != cap
        or not diag.get("bounded_attempted")
        or diag.get("smooth_reason") != "bounds"
        or not all(
            np.allclose(original[k], label[k], rtol=0, atol=1e-12) for k in ("query", "anchor")
        )
    ):
        raise ValueError("Retry changed the query, smooth outcome or bounded step budget")
    stops = {128: original}
    if cap == 2048:
        stops[512] = previous
    for step, earlier in stops.items():
        expected = earlier["diagnostics"]["attempts"][-1]["detail"]["s"]
        reached = diag["bounded_progress"].get(str(step))
        if reached is None or not math.isclose(reached, expected, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"Retry failed to reproduce step {step} (s={expected}, got {reached})")


def _motion(model, data, spec, label, cfg):
    """Archive the applied commands' effect in task space, outside solver accounting."""
    import numpy as np

    t = spec["time"]
    q = t + cfg["K"]
    end = q + cfg["B"]
    start, u = data["x"][0, t], data["u"][0]
    unchanged = model.path(start, np.vstack((spec["prefix"], u[q:end])))
    expert = data["x"][0, t : end + 1]
    actual = unchanged
    if label["accepted"]:
        actual = model.path(start, np.vstack((spec["prefix"], label["actions"])))
        target = model.path(label["anchor"], u[q:end])[-1]
        error = float(np.max(np.abs(actual[-1] / model.scale - target / model.scale)))
        if error > cfg["solver"]["endpoint_tol"] or not math.isclose(
            error, label["endpoint_error"], rel_tol=1e-7, abs_tol=1e-12
        ):
            raise ValueError("Returned correction failed independent endpoint replay")
    return {"expert": expert, "unchanged": unchanged, "actual": actual, "goal": data["goal"]}


def _retry(root, task, out):
    from .pushing_retry_source import step_limit

    case, cap = task["case"], task["cap"]
    frozen = read_json(root / "prepare" / (_case_id(case) + ".json"))
    original = frozen["original"]
    if frozen["case"] != case or digest(original) != case["label_hash"]:
        raise ValueError("Incorrect frozen retry case")
    previous = original
    if cap == 2048:
        previous = read_json(root / _path(512, case) / "decision.json")["label"]
        if not step_limit(previous, 512):
            # A larger step cap cannot affect a solve that terminated for another reason.
            write_json(
                out / "decision.json",
                {"case": case, "cap": cap, "executed": False, "label": previous},
            )
            return
    import numpy as np

    from rechunk.recovery import pushing as plant
    from rechunk.recovery import students
    from rechunk.recovery.transport import dynamics

    from .pushing_jobs import _check_label

    cfg = dict(frozen["cfg"], bounded_max_steps=cap)
    spec = frozen["spec"]
    with np.load(root / "prepare" / f"s{case['seed']}.npz", allow_pickle=False) as archive:
        data = dict(archive)
    model = dynamics(plant)
    label = students.make_label(cfg, data, model, spec, "constrained", key=case["seed"])
    label["proposal_digest"] = digest((case["pulse_mm"], spec))
    _check_label(label, spec, "constrained", "standard", cfg, data)
    _verify_replay(original, previous, label, cap)
    tracks = _motion(model, data, spec, label, cfg)
    with atomic(out / "motion.npz") as tmp:
        np.savez_compressed(tmp, **tracks)
    write_json(out / "decision.json", {"case": case, "cap": cap, "executed": True, "label": label})


def _report(root, config, out):
    import numpy as np

    from rechunk.recovery import telemetry
    from rechunk.recovery.gallery import write_gallery
    from rechunk.recovery.pushing import DT

    from .pushing_retry_report import write_report
    from .pushing_retry_source import step_limit

    selection = read_json(root / "prepare" / "selection.json")
    rows, examples, goals = [], {}, {}
    for case in selection["cases"]:
        frozen = read_json(root / "prepare" / (_case_id(case) + ".json"))
        original = previous = frozen["original"]
        if digest(original) != case["label_hash"] or not step_limit(original, CAPS[0]):
            raise ValueError("Unexpected baseline correction")
        rows.append(_row(case, CAPS[0], original, False))
        # The first selected case per radius is fixed regardless of solver outcomes.
        radius = case["pulse_mm"]
        example = radius not in examples
        if example:
            examples[radius] = {}
        for prior, cap in pairwise(CAPS):
            directory = root / _path(cap, case)
            record = read_json(directory / "decision.json")
            label = record["label"]
            executed = record["executed"]
            if (
                record["case"] != case
                or record["cap"] != cap
                or executed != step_limit(previous, prior)
                or label["proposal_digest"] != original["proposal_digest"]
                or (not executed and label != previous)
            ):
                raise ValueError(f"Unpaired budget retry at {directory}")
            if executed:
                _verify_replay(original, previous, label, cap)
            rows.append(_row(case, cap, label, executed))
            if example and executed:
                with np.load(directory / "motion.npz", allow_pickle=False) as archive:
                    track = examples[radius]
                    goals[radius] = archive["goal"]
                    track["Expert"] = archive["expert"]
                    track["Unchanged"] = archive["unchanged"]
                    suffix = "" if label["accepted"] else " (fallback)"
                    track[f"Cap {cap}{suffix}"] = archive["actual"]
            previous = label

    group = f"peano-pushing-retry-{config['run_id'][:12]}"
    info = {
        "run_name": f"constrained-patch-budget-{config['run_id'][:12]}",
        "cells": {"report": {"kind": "report"}},
        "seeds": sorted({r["seed"] for r in selection["baseline"]}),
        "cfg": selection["cfg"],
        "profile": "full",
        "source": selection["source"],
        "caps": config["caps"],
        "selected": len(selection["cases"]),
    }
    (out / "metrics.jsonl").unlink(missing_ok=True)
    with telemetry.session(config["wandb"], "pushing", out, group, "report", info) as logger:
        write_report(out, rows, selection["baseline"], logger)
        for radius, tracks in examples.items():
            logger.movie(f"bounded-r{radius:03d}", tracks, goal=goals[radius], dt=DT)
        write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))


def run(root, config, task):
    out = root / task["id"]
    if task["stage"] == "prepare":
        _prepare(root, config, out)
    elif task["stage"] == "report":
        _report(root, config, out)
    else:
        _retry(root, task, out)
