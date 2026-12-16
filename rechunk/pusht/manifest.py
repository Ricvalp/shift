"""Completion, integrity and study identity checks, deliberately free of NumPy."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from pathlib import Path

from rechunk.io import digest, read_json, sha256, write_json

PHASES = ("approach", "contact", "push", "rotation", "alignment")
CONDITIONS = ("public", "native")


def revision() -> str:
    """Version the full adapter, including reset, contact and selection rules."""
    return digest({f.name: sha256(f) for f in sorted(Path(__file__).parent.glob("*.py"))})


def version_info(packages=()) -> dict:
    return {
        "adapter": revision(),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }


def provenance(start: float) -> dict:
    # Local paths are not CLI credentials. The only network location is
    # the configured public HTTPS dataset URL, never a command-line token.
    return {
        "command": ["python", "-m", "rechunk", *sys.argv[1:]],
        "started_unix": start,
        "elapsed_seconds": time.time() - start,
        "platform": platform.platform(),
        "processor": platform.processor(),
    }


def validate_split(train: list[int], val: list[int], total: int) -> None:
    ids = train + val
    if (
        not train
        or not val
        or any(type(i) is not int for i in ids)
        or sorted(ids) != list(range(total))
    ):
        raise ValueError("Split must partition all episode IDs exactly once")


def verified(directory: Path, name="manifest.json", marker="COMPLETE.json") -> dict:
    stamp = read_json(directory / marker)
    if stamp["sha256"] != sha256(directory / name):
        raise ValueError(f"{directory / name} changed since completion")
    record = read_json(directory / name)
    if record["fingerprint"] != digest(record["identity"]):
        raise ValueError(f"Bad identity in {directory / name}")
    if record["identity"]["version"]["adapter"] != revision():
        raise ValueError(
            "Push-T adapter changed. Restore the original code or restage in a fresh root."
        )
    return record


def commit(directory, identity, details, name="manifest.json", marker="COMPLETE.json") -> dict:
    """Write the completion marker last. Callers hold the staging lock."""
    if (directory / marker).exists():
        raise FileExistsError(directory / marker)
    record = dict(details, identity=identity, fingerprint=digest(identity))
    write_json(directory / name, record)
    write_json(directory / marker, {"sha256": sha256(directory / name)})
    return record


def check_files(directory: Path, files: dict[str, str]) -> None:
    for rel, expected in files.items():
        path = directory / rel
        if not path.resolve().is_relative_to(directory.resolve()) or sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def dataset(root: Path, *, verify_files=True) -> dict:
    directory = root / "dataset"
    record = verified(directory)
    identity = record["identity"]
    validate_split(identity["train"], identity["val"], identity["cfg"]["episodes"])
    if verify_files:
        check_files(directory, identity["files"])
    return record


def audited(root: Path, ds: dict, condition: str, *, verify_files=True) -> dict:
    if condition not in CONDITIONS:
        raise ValueError("Unknown reference protocol")
    directory = root / "audit" / condition
    record = verified(directory)
    identity = record["identity"]
    if identity["condition"] != condition or identity["dataset"] != ds["fingerprint"]:
        raise ValueError("Stale audit or mixed reference conditions")
    if verify_files:
        check_files(directory, identity["files"])
    return record


def load_selection(root: Path) -> dict:
    """Validate metadata and parent links offline. Data() additionally hashes arrays."""
    root = Path(root)
    record = verified(root, "selection.json", "SELECTED.json")
    identity = record["identity"]
    ds = dataset(root, verify_files=False)
    audit = audited(root, ds, identity["condition"], verify_files=False)
    if identity["audit"] != audit["fingerprint"] or identity["dataset"] != ds["fingerprint"]:
        raise ValueError("Selected IDs no longer match their parents")
    refs = identity["refs"]
    if not refs or len(refs) != len(set(refs)) or not set(refs) <= set(ds["identity"]["train"]):
        raise ValueError("Invalid selected references")
    if refs != [i for i in audit["eligible_order"] if i not in identity["excluded"]][: len(refs)]:
        raise ValueError("Selection order changed")
    if set(identity["anchors"]) != set(map(str, refs)):
        raise ValueError("Missing selected anchor metadata")
    return {
        **identity,
        "fingerprint": record["fingerprint"],
        "train": ds["identity"]["train"],
        "val": ds["identity"]["val"],
    }
