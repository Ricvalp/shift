"""Plan Experiment 1B as disjoint input, proposal, policy and reduction jobs.

Only a worker opens scientific inputs. Every trained policy, including the two
shared controls, has a single owner and uses the same evaluation handoffs.
"""

from argparse import Namespace
from itertools import product
from pathlib import Path

from rechunk.io import read_json, write_json

from . import pushing_bounds as bounds

KINDS = ("exact", "standard", "multistep")
GEOMETRIES = ("standard", "pose", "rotation", "replan")
CONFIRM_OFFSETS = (-0.075, -0.045, -0.015, 0.0, 0.015, 0.045, 0.075)
# The two axes each have mean zero. A nonzero y axis keeps all 49 pairs fresh.
CONFIRM_Y = (-0.075, -0.050, -0.015, 0.005, 0.015, 0.045, 0.075)
# Keep the original policy/cohort names for comparisons with the local study.
PRIMARY = {"lift": "ReCHUNK", "direct": "Direct", "shooting": "Shooting", "fixed": "Fixed"}
EXTRA = {
    "Duplication": "lift",
    "Copied": "lift",
    "Paired lift": "lift",
    "Paired direct": "direct",
    "Matched PATCH": "lift",
    "Matched shooting": "shooting",
}
WINDOWS = ("repeat", "intermediate")
# These controls have no corrected rollout of their own.
SINGLE = ("Base", "Continued BC", "Duplication", "Copied")


def base_id(seed):
    return f"inputs/s{seed}/base"


def _wm_id(seed, kind):
    return f"inputs/s{seed}/{kind}"


def settings(config):
    """Use the workstation's pinned architecture, budgets, RNGs and solver options."""
    from rechunk.recovery import cli, pushing

    args = Namespace(
        task="pushing",
        profile=config["profile"],
        seed=config["seeds"][0],
        shooting=True,
        config=None,
        workers=1,
    )
    cfg = cli.resolve(args, pushing)
    cfg["K"] = 8 if config["study"] == "k8" else 4
    cfg["kinds"] = [kind for kind in config["kinds"] if kind != "exact"]
    if "maneuver" in config:
        from . import pushing_paths

        return pushing_paths.settings(config, cfg)
    if "pulses_mm" in config:
        cfg.update(B=16, pulses_mm=config["pulses_mm"])
        if cfg["H"] != cfg["B"] or cfg["train_pulse"] != bounds.PULSES[0] / 1000:
            raise ValueError("Changed pushing disturbance control or prediction horizon")
    if config.get("intermediate"):
        cfg["intermediate"] = True
        if max(cfg["train_times"]) + 2 * cfg["K"] + cfg["H"] > pushing.STEPS:
            raise ValueError("Missing expert commands after the next replan")
        if cfg["policy_batch"] % 4:
            raise ValueError("Two equally sized corrective groups require a multiple of four")
    if config.get("confirm"):
        if config["profile"] != "full" or config["study"] != "pushing":
            raise ValueError("Held-out handoffs are reserved for the full K=4 study")
        cfg["offsets"] = list(CONFIRM_OFFSETS)
        cfg["offsets_y"] = list(CONFIRM_Y)
    return cfg


def _teacher_id(fit, kind, b, geometry, method, shard, pulse_mm=None):
    metric = geometry if method in ("direct", "lift") else "standard"
    if pulse_mm is not None:
        metric += f"/r{pulse_mm:03d}"
    return f"teacher/s{fit}/{kind}/b{b}/{metric}/{method}/{shard:03d}"


def _required(method, policy):
    if policy in bounds.POOLS:
        return bounds.POOLS[policy][1]
    if policy in ("Matched PATCH", "Matched shooting"):
        return ("lift", "shooting")
    if policy in ("Paired lift", "Paired direct"):
        return ("lift", "direct")
    if policy in ("Base", "Continued BC"):
        return ()
    return (method,)


def _student(fit, kind, b, geometry, method, policy, shards, supervision=None, *, pulse_mm=None):
    slug = policy.lower().replace(" ", "-")
    if pulse_mm is not None:
        slug = f"r{pulse_mm:03d}/{slug}"
    if supervision:
        slug += "-" + supervision
    deps = [
        _teacher_id(fit, kind, b, geometry, source, i, pulse_mm)
        for source in _required(method, policy)
        for i in range(shards)
    ]
    return {
        "stage": "student",
        "id": f"student/s{fit}/{kind}/b{b}/{geometry}/{slug}",
        "depends": [base_id(fit), *deps],
        "seed": fit,
        "kind": kind,
        "B": b,
        "geometry": geometry,
        "method": method,
        "policy": policy,
        **({"pulse_mm": pulse_mm} if pulse_mm is not None else {}),
        **({"supervision": supervision} if supervision else {}),
    }


def stages(
    profile: str,
    seeds: list[int],
    *,
    study: str,
    kinds: list[str],
    horizons: list[int],
    geometries: list[str],
    shards: int,
    confirm: bool = False,
    shooting_horizon: int | None = None,
    intermediate: bool = False,
    pulses_mm: list[int] | None = None,
) -> list[dict]:
    """The proposal index, never its assigned process, determines each random draw."""
    from rechunk.recovery.cli import PILOT, PUSHING

    if profile not in ("pilot", "full") or study not in ("pushing", "k8"):
        raise ValueError("Unknown pushing profile or study")
    for group in (seeds, kinds, horizons, geometries):
        if not group or len(set(group)) != len(group):
            raise ValueError("Expected distinct nonempty seeds, dynamics, horizons and geometries")
    if any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Invalid pushing seed")
    if not set(kinds) <= set(KINDS) or not set(geometries) <= set(GEOMETRIES):
        raise ValueError("Unsupported dynamics or geometry")
    if any(type(b) is not int or b not in (8, 12, 16) for b in horizons):
        raise ValueError("Choose B from 8, 12 and 16")
    if intermediate and (study != "pushing" or tuple(geometries) != ("standard",)):
        raise ValueError("Study intermediate supervision at K=4 with standard geometry")
    if pulses_mm is not None and (
        study != "pushing"
        or intermediate
        or confirm
        or tuple(kinds) != ("exact",)
        or tuple(geometries) != ("standard",)
        or tuple(horizons) != (16,)
        or tuple(pulses_mm) != bounds.PULSES
        or any(type(r) is not int for r in pulses_mm)
    ):
        raise ValueError(
            "Constrained pushing requires exact dynamics, standard geometry, B=16 and fixed radii"
        )
    if shooting_horizon is not None and (not confirm or shooting_horizon not in (8, 12, 16)):
        raise ValueError("A separate shooting horizon is only available for confirmation")
    if confirm and (
        profile != "full"
        or study != "pushing"
        or len(geometries) != 1
        or len(horizons) != 1
        or set(seeds).intersection(range(3321, 3326))
    ):
        raise ValueError("Confirmation needs full K=4, one geometry, one B and fresh seeds")
    if study == "k8" and (
        set(kinds) != set(KINDS) or tuple(horizons) != (8,) or tuple(geometries) != ("standard",)
    ):
        raise ValueError("K=8 requires three dynamics conditions, B=8 and standard geometry")
    draws = PILOT["pushing"]["draws"] if profile == "pilot" else PUSHING["draws"]
    pairs = len(PUSHING["train_times"]) * draws
    if type(shards) is not int or not 1 <= shards <= pairs:
        raise ValueError(f"Expected 1 to {pairs} teacher shards")

    inputs, teachers, policies = [], [], []
    for fit in seeds:
        inputs.append(
            {"stage": "inputs", "id": base_id(fit), "seed": fit, "kind": "base", "depends": []}
        )
        for kind in kinds:
            if kind != "exact":
                inputs.append(
                    {
                        "stage": "inputs",
                        "id": _wm_id(fit, kind),
                        "seed": fit,
                        "kind": kind,
                        "depends": [],
                    }
                )
        for method, policy in (("base", "Base"), ("continued", "Continued BC")):
            policies.append(_student(fit, "shared", 0, "standard", method, policy, shards))
        if pulses_mm:
            for i, method, radius in product(range(shards), bounds.PRIMARY, pulses_mm):
                teachers.append(
                    {
                        "stage": "teacher",
                        "id": _teacher_id(fit, "exact", 16, "standard", method, i, radius),
                        "seed": fit,
                        "kind": "exact",
                        "B": 16,
                        "geometry": "standard",
                        "method": method,
                        "shard": i,
                        "pulse_mm": radius,
                        "depends": [base_id(fit)],
                    }
                )
            for radius, (policy, (method, _)) in product(pulses_mm, bounds.POOLS.items()):
                policies.append(
                    _student(fit, "exact", 16, "standard", method, policy, shards, pulse_mm=radius)
                )
            continue
        lengths = list(horizons)
        if shooting_horizon is not None and shooting_horizon not in lengths:
            lengths.append(shooting_horizon)
        for kind, b in product(kinds, lengths):
            parents = [base_id(fit)]
            if kind != "exact":
                parents.append(_wm_id(fit, kind))
            variants = [(m, g) for g in geometries for m in ("lift", "direct")]
            if confirm and "standard" not in geometries:
                variants.extend([("lift", "standard"), ("direct", "standard")])
            variants.extend([("shooting", "standard"), ("fixed", "standard")])
            if b not in horizons:
                # Extra CCIL-MS baseline with its own frozen development choice.
                variants = [("shooting", "standard")]
            for i, (method, geometry) in product(range(shards), variants):
                teachers.append(
                    {
                        "stage": "teacher",
                        "id": _teacher_id(fit, kind, b, geometry, method, i),
                        "seed": fit,
                        "kind": kind,
                        "B": b,
                        "geometry": geometry,
                        "method": method,
                        "shard": i,
                        "depends": parents.copy(),
                    }
                )
            cohorts = [(m, g, PRIMARY[m]) for m, g in variants]
            if study == "k8" or ((confirm or intermediate) and b in horizons):
                cohorts.extend((m, geometries[0], p) for p, m in EXTRA.items())
            for method, geometry, policy in cohorts:
                modes = WINDOWS if intermediate and policy not in SINGLE else (None,)
                for mode in modes:
                    policies.append(_student(fit, kind, b, geometry, method, policy, shards, mode))

    report = {
        "stage": "report",
        "id": "report",
        "depends": [t["id"] for t in inputs + teachers + policies],
    }
    return [
        {"name": "inputs", "tasks": inputs, "after": [], "gpu": True},
        {"name": "teacher", "tasks": teachers, "after": ["inputs"], "gpu": False},
        {"name": "student", "tasks": policies, "after": ["teacher"], "gpu": True},
        {"name": "report", "tasks": [report], "after": ["student"], "gpu": False},
    ]


def graph(config):
    if "maneuver" in config:
        from . import pushing_paths

        return pushing_paths.graph(config)
    keys = ("profile", "seeds", "study", "kinds", "horizons", "geometries", "shards")
    return stages(
        **{k: config[k] for k in keys},
        confirm=config.get("confirm", False),
        shooting_horizon=config.get("shooting_horizon"),
        intermediate=config.get("intermediate", False),
        pulses_mm=config.get("pulses_mm"),
    )


def run(root: Path, config: dict, task: dict) -> None:
    """Run one task under the dispatcher's lock. Its receipt is committed by the dispatcher."""
    from rechunk.recovery.gallery import write_gallery
    from rechunk.recovery.telemetry import session

    from . import pushing_jobs

    cfg = settings(config)
    if config.get("maneuver") == "passage":
        cfg["gate"] = read_json(root / "reference/gate.json")
    if task.get("B"):
        cfg["B"] = task["B"]
        cfg["geometry"] = task["geometry"]
    if "pulse_mm" in task:
        cfg["pulse_mm"] = task["pulse_mm"]
        cfg["train_pulse"] = task["pulse_mm"] / 1000
    out = root / task["id"]
    stage = task["stage"]
    name = task["id"].replace("/", "-")
    group = tracking_group(config)
    info = {
        "profile": config["profile"],
        "cfg": cfg,
        "seed": task["seed"],
        "device": config["device"],
        "cells": {name: {"kind": task["kind"]}},
        "job": task,
        "group": group,
        "confirm": config.get("confirm", False),
    }
    if "maneuver" in config:
        info["run_name"] = f"{config['maneuver']}-h{cfg['H']}-{name}"
    if "refit_from" in config:
        info.update(
            run_name=f"constrained-patch-512-s{task['seed']}-r{task['pulse_mm']:03d}",
            parent_run_id=config["parent_run_id"],
            retry_run_id=config["retry_run_id"],
            bounded_max_steps=config["bounded_max_steps"],
            added_ids=task["added"],
        )
    record = out / "condition.json"
    if record.exists() and read_json(record) != info:
        raise ValueError(f"Changed pushing task at {out}")
    write_json(record, info)
    # Shard telemetry is aggregated once in the report. Avoid starting hundreds
    # of very short W&B sessions while retaining all per-proposal audit files.
    mode = "disabled" if stage == "teacher" else config["wandb"]
    worker = {
        "inputs": pushing_jobs.inputs,
        "teacher": pushing_jobs.teacher,
        "student": pushing_jobs.student,
    }[stage]
    (out / "metrics.jsonl").unlink(missing_ok=True)
    with session(mode, "pushing", out, group, name, info) as logger:
        worker(root, config, task, cfg, out, logger)
        clips = sorted((out / "motion").glob("*.npz"))
        if clips:
            write_gallery(out, out / "motion.html", clips)


def tracking_group(config):
    if "lock_id" in config or "paths_lock" in config:
        return f"peano-paths-confirm-{config['run_id'][:12]}"
    if "maneuver" in config:
        return f"peano-paths-{config['maneuver']}-h{config['prediction']}-{config['run_id'][:12]}"
    if "refit_from" in config:
        return f"peano-pushing-refit-{config['run_id'][:12]}"
    suffix = "-intermediate" if config.get("intermediate") else ""
    if "pulses_mm" in config:
        suffix = "-constrained"
    return f"peano-{config['study']}{suffix}-{config['run_id'][:12]}"
