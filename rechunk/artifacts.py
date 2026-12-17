"""Immutable stage receipts and atomic, restartable attempt journals."""

import datetime
import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path
from .io import digest, host_info, read_json, sha256, write_json


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


@contextmanager
def lock(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Already running {path}") from exc
        yield


def inventory(path):
    return {
        str(p.relative_to(path)): sha256(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
        and not p.name.startswith(".")
        and p.name not in {"DONE.json", "FAILED.json", "resume.pt"}
        and "journal" not in p.relative_to(path).parts
    }


def receipt(path, ident, mode="full"):
    done = read_json(path / "DONE.json")
    if done["id"] != ident or digest(done["files"]) != done["checksum"]:
        raise ValueError(f"Stale completion {path}")
    if mode != "quick":
        for name, expected in done["files"].items():
            # The compact transfer includes JSON histories under models/ as well.
            if mode == "small" and name.endswith((".pt", ".gz", ".npz")):
                continue
            if sha256(path / name) != expected:
                raise ValueError(f"Corrupt artifact {path / name}")
    return done


def statuses(m, root, mode="quick", needed=None):
    """Read-only. Validate parent receipt identities in topological order."""
    from .design import STAGES

    states, hashes = {}, {}
    for stage in STAGES:
        for r in m["rows"][stage]:
            key = r["id"]
            if needed is not None and key not in needed:
                continue
            path = root / key
            if not (path / "DONE.json").exists():
                states[key] = (
                    "failed"
                    if (path / "FAILED.json").exists()
                    else ("partial" if path.exists() else "missing")
                )
                continue
            try:
                done = receipt(path, key, mode)
                if done["parents"] != {p: hashes[p] for p in r["parents"]}:
                    raise ValueError("Stale parents")
                hashes[key] = done["checksum"]
                states[key] = "ok"
            except (OSError, ValueError, KeyError) as err:
                states[key] = f"invalid ({err})"
    return states


@contextmanager
def transaction(path, ident, metadata, parents, resume):
    with lock(path):
        start = time.monotonic()
        if (path / "DONE.json").exists():
            raise FileExistsError(f"Completed artifact {path}")
        meta = path / "run.json"
        if meta.exists():
            if not resume:
                raise ValueError(f"Use --resume for {path}")
            old = read_json(meta)
            if old["id"] != ident or old["parents"] != parents:
                raise ValueError("Changed inputs on resume")
        elif any(not f.name.startswith(".") for f in path.iterdir()):
            raise ValueError(f"Refusing to overwrite unrelated {path}")
        else:
            write_json(
                meta,
                dict(
                    metadata,
                    id=ident,
                    run_id=digest([ident, parents]),
                    parents=parents,
                    started=stamp(),
                    **host_info(),
                ),
            )
        # Keep a lightweight log for each allocation, including interrupted retries.
        history = path / "invocations"
        history.mkdir(exist_ok=True)
        record_path = history / f"{len(list(history.glob('*.json'))):05}.json"
        event = dict(started=stamp(), resume=resume, **host_info())
        write_json(record_path, event)
        try:
            (path / "FAILED.json").unlink(missing_ok=True)
            yield
            write_json(record_path, dict(event, finished=stamp(), seconds=time.monotonic() - start))
            files = inventory(path)
            write_json(
                path / "DONE.json",
                dict(
                    id=ident,
                    files=files,
                    checksum=digest(files),
                    parents=parents,
                    finished=stamp(),
                    last_seconds=time.monotonic() - start,
                ),
            )
        except BaseException as e:
            write_json(path / "FAILED.json", dict(when=stamp(), error=repr(e)))
            raise


class Journal:
    """One append-only newline JSON file per shard. Only a torn final record may be retried."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}
        with self.path.open("a+b") as f:
            f.seek(0)
            while True:
                offset = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    f.truncate(offset)
                    break
                record = json.loads(raw)
                key = record["id"]
                if key in self.rows or digest(record["value"]) != record["hash"]:
                    raise ValueError("Duplicate or corrupt journal entry")
                self.rows[key] = record["value"]

    def get(self, key, make):
        from .io import encode

        if key not in self.rows:
            obj = make()
            payload = encode(dict(id=key, value=obj, hash=digest(obj)))
            with self.path.open("a") as f:
                f.write(payload + "\n")
            self.rows[key] = json.loads(payload)["value"]
        return self.rows[key]
