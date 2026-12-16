"""Atomic artifacts, stable identifiers and lightweight provenance (standard library)."""

import csv
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ("numpy", "scipy", "matplotlib", "torch", "pymunk", "shapely", "zarr", "numcodecs")


def versions():
    result = {"python": platform.python_version()}
    for name in DEPS:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def code_id():
    """Hash runnable source including untracked files, independent of checkout path."""
    paths = [
        ROOT / "pyproject.toml",
        *ROOT.glob("requirements*.txt"),
        *(ROOT / "rechunk").rglob("*.py"),
        *(ROOT / "hpc").glob("*.sbatch"),
    ]
    return digest({str(p.relative_to(ROOT)): sha256(p) for p in paths})


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _default(obj):
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(type(obj))


def encode(obj):
    return json.dumps(obj, default=_default, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def seed(*parts):
    return int(digest(parts)[:16], 16) % (2**31)


@contextmanager
def atomic(path):
    """Yield a sibling temporary filename, publish only on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-", suffix=path.suffix)
    os.close(fd)
    try:
        yield Path(tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_text(path, value):
    with atomic(path) as tmp:
        tmp.write_text(value, encoding="utf-8")


def write_json(path, value):
    write_text(path, encode(value) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: encode(v) if isinstance(v, (list, tuple, dict)) or getattr(v, "ndim", 0) else v
                for k, v in row.items()
            }
        )
    write_text(path, f.getvalue())


def host_info():
    return dict(
        host=platform.node(),
        platform=platform.platform(),
        executable=sys.executable,
        job=os.environ.get("SLURM_JOB_ID"),
        array=os.environ.get("SLURM_ARRAY_TASK_ID"),
        command=sys.argv,
    )  # No credentials are accepted by experiment CLIs.
