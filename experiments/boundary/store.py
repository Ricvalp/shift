"""Immutable stage receipts, per-anchor gzip streams and parent validation."""

import gzip
import json
from pathlib import Path

from rechunk.artifacts import lock, receipt, transaction
from rechunk.io import atomic, digest, encode, read_json, write_json


def init(root, meta, resume):
    with lock(root):
        path = root / "manifest.json"
        if path.exists():
            if read_json(path) != meta or not resume:
                raise ValueError(
                    f"{root} already exists. Use --resume with identical settings or choose a fresh --out."
                )
        elif any(not p.name.startswith(".") for p in root.iterdir()):
            raise ValueError(f"Refusing to overwrite {root}")
        else:
            write_json(path, meta)


def identify(meta, task, parents):
    return digest([digest(meta), task, parents])


def ready(root, meta, name, seen=None):
    if seen is None:
        seen = {}
    if name not in seen:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid stage path")
        p = root / name
        info = read_json(p / "run.json")
        task = info["task"]
        if task["name"] != name or info["study"] != digest(meta):
            raise ValueError(f"Wrong study or stage {p}")
        parents = {k: ready(root, meta, k, seen)[1]["checksum"] for k in info["parents"]}
        done = receipt(p, identify(meta, task, parents))
        if done["parents"] != parents or "run.json" not in done["files"]:
            raise ValueError(f"Stale parents {p}")
        seen[name] = (task, done)
    return seen[name]


def stage(root, meta, task, parents, resume, run):
    name = task["name"]
    dest = root / name
    ident = identify(meta, task, parents)
    if (dest / "DONE.json").exists():
        if not resume:
            raise FileExistsError(dest)
        rec = receipt(dest, ident)
        if rec["parents"] != parents:
            raise ValueError("Changed parents")
        return rec, False
    info = dict(study=digest(meta), task=task, device="cpu", resource=meta["resource"])
    with transaction(dest, ident, info, parents, resume):
        run(dest)
    return receipt(dest, ident), True


def scan(root, meta, stages, seen=None):
    """Freeze a list of complete shards. Readers never create or repair them."""
    paths = sorted(
        {
            p.parent
            for s in stages
            for p in (root / s).rglob("*.json")
            if p.name in {"run.json", "DONE.json", "FAILED.json"}
        }
    )
    seen = {} if seen is None else seen
    valid = {}
    ignored = {}
    for path in paths:
        name = path.relative_to(root).as_posix()
        if not (path / "DONE.json").exists():
            ignored[name] = "failed" if (path / "FAILED.json").exists() else "in progress"
            continue
        try:
            valid[name] = ready(root, meta, name, seen)
        except (ValueError, OSError, KeyError, TypeError) as e:
            ignored[name] = str(e)
    return valid, ignored


def save_rows(folder, rows):
    totals = dict(records=0, proposals=0, model_valid=0, verified_first=0)
    with atomic(folder / "records.jsonl.gz") as path, gzip.open(path, "wt", compresslevel=3) as f:
        for record in rows:
            f.write(encode(record) + "\n")
            totals["records"] += 1
            if record["kind"] == "proposal":
                totals["proposals"] += 1
                totals["model_valid"] += int(record["model_valid"])
                totals["verified_first"] += int(bool(record["first"] and record["valid"]))
    write_json(folder / "counts.json", totals)


def records(path):
    with gzip.open(path / "records.jsonl.gz", "rt") as f:
        for line in f:
            yield json.loads(line)
