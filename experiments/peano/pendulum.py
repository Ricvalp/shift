"""Peano tasks for the 64-command pendulum coverage and stabilization study.

The graph is data-independent. One task owns each teacher/anchor, each
pretraining checkpoint and each student fit plus evaluation. No inner pools.
Planning imports only the standard library and inert IO helpers.
"""

from pathlib import Path

from rechunk.io import read_json, seed, write_json

B = 64
TEACHERS = ("shooting", "direct", "lift", "constrained")
PAIRED = ("shooting", "constrained")
LATE_RADII = (0.5, 1, 1.5, 2, 2.5, 3, 4)
TIMES = (100, 350)


def settings(profile, data_seed):
    if profile not in ("pilot", "full") or type(data_seed) is not int or data_seed < 0:
        raise ValueError("Expected a pilot or full profile and nonnegative data seed")
    full = profile == "full"
    return {
        "profile": profile,
        "data_seed": data_seed,
        "anchors": 50 if full else 2,
        "episodes": 100 if full else 4,
        "split": "test" if full else "pilot",
        # Retain the prior test cases for development. Other banks use new episodes.
        "eval_seed": 73219 if data_seed == 3321 else seed("pendulum-test", data_seed),
        "equal_repeats": 5 if full else 1,
        "batch": 512,
        "width": 128,
        "lr": 0.001,
        "base_updates": 800 if full else 16,
        "post_updates": 400 if full else 8,
        "horizon": B,
        "torque": 3,
        "late_radii": list(LATE_RADII),
    }


def pools(cfg):
    """IDs in the control pool refer to a frozen base or continued clean BC."""
    yield "control", ("base", "continued")
    controls = ("duplicate", "copied") if cfg["profile"] == "full" else ()
    yield "natural", (*TEACHERS, *controls)
    yield "matched", TEACHERS
    yield "pairwise", PAIRED
    for repeat in range(cfg["equal_repeats"]):
        yield f"equal-{repeat}", PAIRED


def stages(profile: str, seeds: list[int], *, data_seed: int = 3321):
    cfg = settings(profile, data_seed)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not all(type(s) is int and 0 <= s < 2**63 for s in seeds)
    ):
        raise ValueError("Expected unique fit seeds")
    result = []
    ids = {}

    def add(name, after, tasks):
        deps = [path for key in after for path in ids[key]]
        for task in tasks:
            task.update(stage=name)
            task.setdefault("depends", deps)
        ids[name] = [t["id"] for t in tasks]
        result.append({"name": name, "after": after, "tasks": tasks, "gpu": False})

    add("prepare", [], [{"id": "data"}])
    add("bank", ["prepare"], [{"id": "bank"}])
    bases = []
    students = []
    for fit_seed in seeds:
        for H in (1, B):
            ident = f"h{H}-s{fit_seed}"
            base = f"base/{ident}"
            bases.append({"id": base, "H": H, "seed": fit_seed, "updates": cfg["base_updates"]})
            for pool, methods in pools(cfg):
                for arm in methods:
                    students.append(
                        {
                            "id": f"policy/{ident}-{pool}-{arm}",
                            "parent": base,
                            "depends": [
                                "data",
                                "bank",
                                base,
                                *(["labels"] if pool != "control" else []),
                            ],
                            "H": H,
                            "K": 1 if H == 1 else 4,
                            "seed": fit_seed,
                            "arm": arm,
                            "pool": pool,
                            "updates": cfg["base_updates" if arm == "base" else "post_updates"],
                        }
                    )
    add("base", ["prepare"], bases)
    add(
        "teachers",
        ["prepare"],
        [
            {"id": f"teachers/a{slot:02d}/{method}", "slot": slot, "method": method}
            for slot in range(cfg["anchors"])
            for method in TEACHERS
        ],
    )
    add("labels", ["teachers"], [{"id": "labels", "depends": ["data", *ids["teachers"]]}])
    add("students", ["base", "labels", "bank"], students)
    add(
        "report",
        ["students"],
        [{"id": "report", "depends": ["data", "labels", "bank", *ids["base"], *ids["students"]]}],
    )
    return result


def _fit(root, task, cfg, out, log, *, added=None, parent=None):
    from experiments.pendulum_students import training

    training.train(
        root / "data",
        out,
        H=task["H"],
        count=8,
        seed=task["seed"],
        updates=task["updates"],
        batch=cfg["batch"],
        width=cfg["width"],
        lr=cfg["lr"],
        parent=parent,
        added=added,
        log=log.callback("train"),
        replay_log=True,
    )
    info = read_json(out / "fit.json")
    log.metrics("fit", dict(info, **{"final_" + k: v for k, v in info["final"].items()}))


def _student(root, task, cfg, dest, log):
    from experiments.pendulum_students import evaluation, training

    from .pendulum_data import examples
    from .pendulum_report import scopes

    parent = root / task["parent"]
    model = parent
    if task["arm"] != "base":
        extra = None
        if task["pool"] != "control":
            extra, pool = examples(root / "labels", task)
            write_json(dest / "cohort.json", pool)
        _fit(root, task, cfg, dest, log, parent=parent, added=extra)
        model = dest
    net = training.load(model, task["H"], cfg["width"])
    outcomes = evaluation.evaluate(root / "bank", dest, net, task["H"], task["K"])
    for name, rows in scopes(outcomes).items():
        log.metrics(
            f"evaluation/{name}",
            {
                "trials": len(rows),
                "hold": sum(r["hold"] for r in rows) / len(rows),
                "occupancy": sum(r["occupancy"] for r in rows) / len(rows),
                "expert_hold": sum(r["expert_hold"] for r in rows) / len(rows),
            },
        )


def _upload_fits(run, sdk, root, config):
    """Mirror durable scalar histories in tables using one connection per dataset."""
    import json

    tables = {"evaluation": []}
    for stage in stages(config["profile"], config["seeds"], data_seed=config["data_seed"]):
        if stage["name"] not in ("base", "students"):
            continue
        for task in stage["tasks"]:
            key = dict(
                task=task["id"],
                H=task["H"],
                seed=task["seed"],
                arm=task.get("arm", "pretrain"),
                pool=task.get("pool", "control"),
            )
            summary = dict(key)
            with (root / task["id"] / "metrics.jsonl").open() as stream:
                for line in stream:
                    metrics = json.loads(line)
                    if "train/update" in metrics:
                        tables.setdefault(f"training-h{task['H']}", []).append({**key, **metrics})
                    else:
                        summary.update(metrics)
            tables["evaluation"].append(summary)
    for name, rows in tables.items():
        columns = list(dict.fromkeys(k for row in rows for k in row))
        data = [[r.get(k) for k in columns] for r in rows]
        run.log({f"fits/{name}": sdk.Table(columns=columns, data=data)})


def run(root: Path, config: dict, task: dict) -> None:
    from rechunk.recovery import telemetry

    from . import pendulum_data as data

    cfg = settings(config["profile"], config["data_seed"])
    dest = root / task["id"]
    stage = task["stage"]
    if stage == "prepare":
        return data.prepare(cfg, dest)
    if stage == "bank":
        return data.bank(root, cfg, dest)
    if stage == "teachers":
        return data.teacher(root, task, dest)
    if stage == "labels":
        return data.assemble(root, cfg, dest)

    # Short CPU fits can overwhelm the tracker when five datasets run in parallel.
    label = task["id"].replace("/", "-")
    group = f"peano-pendulum-d{cfg['data_seed']}-{config['run_id'][:12]}"
    info = {
        "experiment": "pendulum-coverage",
        "cfg": cfg,
        "seed": task.get("seed", config["seeds"][0]),
        "cells": {label: {"kind": stage}},
        "task": task,
        "run_id": config["run_id"],
    }
    (dest / "metrics.jsonl").unlink(missing_ok=True)
    bundled = config.get("wandb_per_dataset", False)
    mode = "disabled" if bundled and stage != "report" else config["wandb"]
    if bundled and stage == "report":
        info.update(run_name=f"pendulum-d{cfg['data_seed']}-report", wandb_per_dataset=True)
    with telemetry.session(mode, "pendulum", dest, group, label, info) as logger:
        if stage == "base":
            _fit(root, task, cfg, dest, logger)
        elif stage == "students":
            _student(root, task, cfg, dest, logger)
        elif stage == "report":
            from .pendulum_report import report

            report(root, cfg, config["seeds"], dest, logger)
            if bundled and logger.tracker:
                logger.tracker.send(_upload_fits, root, config)
        else:
            raise ValueError(f"Unknown pendulum stage {stage}")
