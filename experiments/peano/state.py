"""Checksummed plans, attempt logs, and per-task completion on shared storage."""

import os
from pathlib import Path

from rechunk.artifacts import lock, stamp
from rechunk.io import digest, host_info, read_json, sha256, write_json

from . import design


def load(root, run_id=None, *, check_source=False):
    plan = read_json(root / "plan.json")
    ident = plan.pop("run_id")
    if plan["schema"] != design.SCHEMA or digest(plan) != ident or (run_id and ident != run_id):
        raise ValueError(f"Changed or unsupported plan at {root}")
    design.validate(plan["stages"])
    if check_source and plan["software"] != design.software():
        raise ValueError("Source or environment changed. Restore this run's checkout and packages.")
    return dict(plan, run_id=ident)


def dependencies(plan):
    """Include transitive inputs in the integrity check even after a stage barrier."""
    result = {}
    stages = {}
    for stage in plan["stages"]:
        direct = [key for name in stage["after"] for key in stages[name]]
        stages[stage["name"]] = []
        for t in stage["tasks"]:
            parents = t.get("depends", direct)
            result[t["id"]] = tuple(dict.fromkeys(parents))
            stages[stage["name"]].append(t["id"])
    return result


def files(path):
    return {
        str(p.relative_to(path)): sha256(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    }


def marker(root, key):
    return root / ".completed" / (key + ".json")


def verify(root, plan, *, keys=None, full=True, require_all=False):
    """Visit each ancestor once per bundle. Missing jobs are allowed only for status/resume."""
    graph = dependencies(plan)
    good = {}

    def visit(key):
        if key in good:
            return good[key]
        path = marker(root, key)
        if not path.is_file():
            raise ValueError(f"Missing completed input {key}")
        row = read_json(path)
        checksum = row.pop("checksum")
        if (
            row["run_id"] != plan["run_id"]
            or row["task"] != key
            or digest(row) != checksum
            or row["parents"] != {p: visit(p) for p in graph[key]}
        ):
            raise ValueError(f"Invalid receipt for {key}")
        if full and (not row["files"] or files(root / key) != row["files"]):
            raise ValueError(f"Changed or missing artifacts for {key}")
        good[key] = checksum
        return checksum

    for key in graph if keys is None else keys:
        if require_all or marker(root, key).exists():
            visit(key)
    return good


def execute(root: Path, config, task, parents, run):
    """A partial task can retry only with its original inputs. Never replace a completed task."""
    key = task["id"]
    directory = root / ".attempts" / key
    with lock(directory):
        if marker(root, key).exists():
            raise FileExistsError(f"Already completed {key}")
        out = root / key
        work = directory / "inputs.json"
        identity = {"run_id": config["run_id"], "task": key, "parents": parents}
        if work.exists():
            if read_json(work) != identity:
                raise ValueError(f"Changed inputs for {key}")
        elif out.exists():
            raise FileExistsError(f"Unmanaged task directory {out}")
        else:
            write_json(work, identity)
        out.mkdir(exist_ok=True, parents=True)
        started = dict(start=stamp(), gpu=os.environ.get("SHIFT_GPU_MODEL"), **host_info())
        path = directory / f"attempt-{len(list(directory.glob('attempt-*'))):04d}.json"
        write_json(path, started)
        try:
            print(f"Starting {key} on {config['device']}", flush=True)
            run(root, config, task)
            inventory = files(out)
            if not inventory:
                raise ValueError(f"No output files for {key}")
            success = dict(started, end=stamp(), ok=True)
            write_json(path, success)
            row = dict(identity, files=inventory, attempt=path.name, finished=success["end"])
            write_json(marker(root, key), dict(row, checksum=digest(row)))
            print(f"Saved {key}", flush=True)
        except BaseException as exc:
            write_json(path, dict(started, end=stamp(), ok=False, error=type(exc).__name__))
            raise
