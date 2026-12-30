"""Orchestration for CPU diagnostics and matched student training."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from experiments.boundary import store
from rechunk import tracking
from rechunk.artifacts import lock
from rechunk.io import digest, read_json, write_json, write_text
from rechunk.recovery import telemetry

from . import design as d


def session(mode, meta, task, out, *, replay=False):
    cfg = meta["cfg"]
    label = task["name"].replace("/", "-")
    group = f"pendulum-students-{cfg['split']}-{digest(meta)[:12]}"
    info = {
        "experiment": d.EXPERIMENT,
        "cells": {label: {"kind": task["stage"]}},
        "group": group,
        "cfg": cfg,
        "seed": task.get("seed", cfg["seeds"][0]),
        "software": meta["software"],
        "task": task,
        "source_id": meta["source_id"],
    }
    return telemetry.session(mode, "pendulum", out, group, label, info, replay=replay)


def fit(root, meta, task, mode, dest):
    from . import labels, training

    cfg = meta["cfg"]
    added = None
    if task["B"]:
        added = labels.examples(root / "data", task["B"], task["H"], task["pool"], task["arm"])
    parent = root / task["parent"] if task["parent"] else None
    (dest / "metrics.jsonl").unlink(missing_ok=True)
    with session(mode, meta, task, dest) as logger:
        # A retry starts a fresh W&B run. The checkpoint's learning curve is authoritative.
        training.train(
            root / "data",
            dest,
            H=task["H"],
            count=task["count"],
            seed=task["seed"],
            updates=task["updates"],
            batch=cfg["batch"],
            width=cfg["width"],
            lr=cfg["lr"],
            parent=parent,
            added=added,
            log=logger.callback("train"),
            replay_log=True,
            snapshots=tuple(task["snapshots"]),
        )
        saved = read_json(dest / "fit.json")
        logger.metrics("fit", dict(saved, **{"final_" + k: v for k, v in saved["final"].items()}))


def evaluate(root, meta, task, dest):
    from . import evaluation, training

    cfg = meta["cfg"]
    path = root / task["model"]
    if task["intermediate"] is not None:
        path = path / f"step-{task['intermediate']}"
    policy = training.load(path, task["H"], cfg["width"])
    evaluation.evaluate(root / "bank", dest, policy, task["H"], task["K"])
    if cfg["split"] == "diagnostic":
        evaluation.diagnostics(root / "data", root / "bank", dest, policy, task["count"])


def _work(root, meta, mode, resume, job):
    task, parents = job
    fn = (
        partial(fit, root, meta, task, mode)
        if task["stage"] == "fit"
        else partial(evaluate, root, meta, task)
    )
    rec, ran = store.stage(root, meta, task, parents, resume, fn)
    return task["name"], rec["checksum"], rec["last_seconds"], ran


def execute(root, meta, args, tasks, inputs):
    # A complete immutable request makes missing work visible even if killed before worker startup.
    ident = digest(tasks)
    request = {"name": f"requests/{ident[:16]}", "stage": "request", "plan": ident}
    store.stage(
        root,
        meta,
        request,
        inputs,
        args.resume,
        lambda dest: write_json(dest / "tasks.json", tasks),
    )
    done = dict(inputs)
    remaining = dict(tasks)
    worker = partial(_work, root, meta, args.wandb, args.resume)
    with ProcessPoolExecutor(
        max_workers=min(len(tasks), args.workers), mp_context=get_context("spawn")
    ) as executor:
        while remaining:
            level = [
                (t, {p: done[p] for p in t["depends"]})
                for t in remaining.values()
                if all(p in done for p in t["depends"])
            ]
            if not level:
                raise ValueError(f"No available parents for {list(remaining)}")
            for name, checksum, seconds, ran in executor.map(worker, level):
                del remaining[name]
                done[name] = checksum
                print(
                    f"{len(tasks) - len(remaining)}/{len(tasks)} {name} {'saved' if ran else 'verified'} {seconds:.2f}s",
                    flush=True,
                )


def initialize(root, args):
    from . import evaluation, labels

    cfg, tasks = d.build(args)
    source = args.source.resolve()
    if source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("Choose disjoint boundary and student roots")
    parent = labels.snapshot(source, labels=bool(cfg["blocks"]))
    if parent["seed"] != d.SEEDS[0]:
        raise ValueError("The archived BC must use the historical training seed")
    meta = {
        "experiment": d.EXPERIMENT,
        "cfg": cfg,
        "source": str(source),
        "source_id": digest(parent),
        "software": d.software(),
        "resource": cfg["resource"],
    }
    store.init(root, meta, args.resume)
    data, _ = store.stage(
        root,
        meta,
        {"name": "data", "stage": "data"},
        {},
        args.resume,
        lambda dest: labels.import_bank(source, dest, parent, cfg["blocks"]),
    )
    if digest(read_json(root / "data/source.json")) != meta["source_id"]:
        raise ValueError("Source snapshot mismatch")
    inputs = {"data": data["checksum"]}
    bank, _ = store.stage(
        root,
        meta,
        {"name": "bank", "stage": "bank"},
        inputs,
        args.resume,
        lambda dest: evaluation.create_bank(
            root / "data", dest, cfg["split"], cfg["eval_seed"], cfg["episodes"]
        ),
    )
    inputs["bank"] = bank["checksum"]
    print(
        f"Verified inputs. {cfg['split']} evaluation bank with {cfg['episodes']} new reset episodes.",
        flush=True,
    )
    return meta, tasks, inputs


def catalog(root, meta):
    valid, ignored = store.scan(root, meta, ["data", "bank", "requests", "fit", "eval"])
    graph = {}
    for name, (request, _) in valid.items():
        if request["stage"] != "request":
            continue
        tasks = read_json(root / name / "tasks.json")
        if digest(tasks) != request["plan"]:
            raise ValueError(f"Inconsistent task list in {name}")
        for key, t in tasks.items():
            if t["name"] != key or graph.setdefault(key, t) != t:
                raise ValueError(f"Conflicting tasks for {key}")
    # A missing/damaged request must never silently add unlisted policies
    # to the result tables. Exclude dependent evaluation stages as well.
    for key, (task, _) in list(valid.items()):
        if task["stage"] in ("eval", "fit") and (
            key not in graph
            or any(p not in graph and p not in ("data", "bank") for p in task["depends"])
        ):
            ignored[key] = "no verified request for task or its parent"
            del valid[key]
    inventory = []
    for key, t in sorted(graph.items()):
        status = "missing"
        if key in valid:
            task, rec = valid[key]
            if t != task or sorted(task["depends"]) != sorted(rec["parents"]):
                raise ValueError(f"Changed task {key}")
            status = "verified"
        elif key in ignored:
            status = ignored[key]
        inventory.append({"name": key, "status": status, "stage": t["stage"], "seed": t["seed"]})
    return valid, ignored, inventory


def report(root, meta, args):
    from . import reporting

    valid, ignored, inventory = catalog(root, meta)
    if "bank" not in valid or not any(task["stage"] == "eval" for task, _ in valid.values()):
        raise ValueError(f"No verified evaluation. Check inspect. Ignored stages {ignored}")
    parents = {k: rec["checksum"] for k, (_, rec) in valid.items()}
    snapshot = {
        "parents": parents,
        "ignored": ignored,
        "figures": not args.no_figures,
        "paper": args.paper,
    }
    name = "reports/" + digest(snapshot)[:16]
    task = {"name": name, "stage": "report", "paper": args.paper, "figures": not args.no_figures}

    def save(dest):
        # A retry starts the complete reduction again under the report lock.
        # Never append to an interrupted or partly written metric stream.
        (dest / "metrics.jsonl").unlink(missing_ok=True)
        write_json(dest / "snapshot.json", snapshot)
        with session(args.wandb, meta, task, dest) as logger:
            reporting.report(root, meta, valid, inventory, ignored, dest, logger, task)

    with lock(root / "reports"):
        _, ran = store.stage(root, meta, task, parents, args.resume, save)
        write_text(root / "LATEST", name + "\n")
    print(f"{'Saved' if ran else 'Verified'} report {root / name / 'report.md'}", flush=True)
    if not ran and args.wandb != "disabled":
        print("Saved report unchanged. Use publish to mirror its metrics and media.")


def inspect(root, meta, args):
    if args.task:
        task, rec = store.ready(root, meta, args.task)
        print(json.dumps({"task": task, "done": rec}, indent=2))
        return
    valid, ignored, inv = catalog(root, meta)
    latest = None
    latest_error = None
    current = False
    if (root / "LATEST").is_file():
        try:
            latest = (root / "LATEST").read_text().strip()
            task, rec = store.ready(root, meta, latest)
            if task["stage"] != "report":
                raise ValueError("LATEST does not point to a report")
            current = rec["parents"] == {k: r["checksum"] for k, (_, r) in valid.items()}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            latest_error = str(exc)
    print(
        json.dumps(
            {
                "settings": meta["cfg"],
                "source": meta["source"],
                "verified": len(valid),
                "pending": [r for r in inv if r["status"] != "verified"],
                "ignored": ignored,
                "latest": latest,
                "latest_error": latest_error,
                "latest_covers_verified": current,
            },
            indent=2,
        )
    )


def publish(root, meta, args):
    """Send only a previously committed fit or report. No inference or rendering."""
    name = args.task or (root / "LATEST").read_text().strip()
    task, rec = store.ready(root, meta, name)
    if task["stage"] not in ("fit", "report"):
        raise ValueError("Publish a verified report or fit task")
    dest = root / name
    with session(args.wandb, meta, task, dest, replay=True) as logger:
        tracker = logger.tracker
        if task["stage"] == "fit":
            info = read_json(dest / "fit.json")
            tracker.send(telemetry._define, "train")
            import csv

            with (dest / "learning.csv").open() as f:
                for row in csv.DictReader(f):
                    item = {f"train/{k}": float(v) for k, v in row.items()}
                    tracker.send(
                        telemetry._send, dict(item, **{"train/update": item["train/updates"]})
                    )
            tracker.send(telemetry._send, {f"fit/final_{k}": v for k, v in info["final"].items()})
        else:
            with (dest / "metrics.jsonl").open() as f:
                for line in f:
                    tracker.send(telemetry._send, json.loads(line))
            for filename in rec["files"]:
                item = dest / filename
                if filename.startswith("motion/") and item.suffix == ".gif":
                    tracker.send(telemetry._media, item.stem, item, item.with_suffix(".png"))
                elif item.parent == dest and item.suffix == ".png":
                    logger.figure(item.stem, item)


def run(args):
    root = args.out.resolve()
    if args.wandb != "disabled":
        if root.is_relative_to(Path("runs/tracking").resolve()) or Path(
            "runs/tracking"
        ).resolve().is_relative_to(root):
            raise ValueError("The study root must be separate from W&B storage")
        tracking.preflight(args.wandb)
    if set(args.stages) & {"single", "chunk", "diagnose"}:
        meta, tasks, inputs = initialize(root, args)
        execute(root, meta, args, tasks, inputs)
    else:
        meta = read_json(root / "manifest.json")
        if meta["experiment"] != d.EXPERIMENT:
            raise ValueError("Not a pendulum student root")
        if args.stages == ["inspect"]:
            return inspect(root, meta, args)
        if args.stages == ["publish"]:
            return publish(root, meta, args)
        if d.software() != meta["software"]:
            raise ValueError("Report code or dependencies changed. Restore the original checkout.")
    if "report" in args.stages:
        report(root, meta, args)
