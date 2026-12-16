"""One-time archive import. Only the explicit --download path accesses the web."""

from __future__ import annotations

import math
import shutil
import stat
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from rechunk.io import atomic, digest, read_json, sha256

from .manifest import commit, dataset, provenance, validate_split, version_info

KEYS = ("data/state", "data/action", "data/n_contacts", "meta/episode_ends")


def validate_config(cfg):
    counts = [
        cfg[k] for k in ("episodes", "train_count", "H", "K", "min_windows", "branch_probe_steps")
    ]
    if any(type(n) is not int for n in [*counts, cfg["phase"]["push_contacts"]]):
        raise ValueError("Counts and horizons must be integers")
    if type(cfg["native_legacy_without_match"]) is not bool:
        raise ValueError("The native legacy flag must be boolean")
    if (cfg["H"], cfg["K"]) != (16, 4):
        raise ValueError("Phase extraction and teacher timelines must agree")
    if not 0 < cfg["train_count"] < cfg["episodes"] or not 1 <= cfg["min_windows"]:
        raise ValueError("Invalid split or required window count")
    for key in ("split_seed", "selection_seed", "reset_seed_offset"):
        if type(cfg[key]) is not int or not 0 <= cfg[key] <= 2**32 - cfg["episodes"]:
            raise ValueError(f"Bad seed: {key}")
    if not all(math.isfinite(x) and x >= 0 for x in cfg["tolerance"].values()):
        raise ValueError("Nonfinite or negative audit threshold")
    if not 1 <= cfg["phase"]["push_contacts"] <= cfg["K"] or cfg["branch_probe_steps"] < 1:
        raise ValueError("Bad phase/probe duration")
    if not 0 <= cfg["phase"]["alignment_coverage"] < 0.95:
        raise ValueError("Bad alignment threshold")
    if not all(math.isfinite(x) and x > 0 for x in cfg["phase"].values()):
        raise ValueError("Bad phase threshold")
    url = urllib.parse.urlsplit(cfg["source"])
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or not cfg["export"].endswith(".zarr")
        or Path(cfg["export"]).name != cfg["export"]
    ):
        raise ValueError("Expected a public HTTPS URL and a single Zarr directory name")


def fetch(root, url):
    path = root / "source" / "pusht.zip"
    checksum = path.with_suffix(".sha256")
    if path.exists():
        if not checksum.exists() or checksum.read_text().strip() != sha256(path):
            raise ValueError(f"Inspect previously staged {path} and its checksum before retrying")
        return path
    with atomic(path) as tmp:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            if not response.url.startswith("https://"):
                raise ValueError("Insecure archive redirect")
            shutil.copyfileobj(response, out)
            if response.headers.get("Content-Length") and out.tell() != int(
                response.headers["Content-Length"]
            ):
                raise OSError("Truncated Push-T archive")
        with atomic(checksum) as stamp:
            stamp.write_text(sha256(tmp) + "\n")
    return path


def extract(path: Path, dest: Path, export: str):
    """Extract only the relevant Zarr arrays, ignoring images and alternative exports."""
    selected = None
    size = 0
    with zipfile.ZipFile(path, "r") as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if entry.is_dir() or export not in parts or "__MACOSX" in parts:
                continue
            if (
                not parts
                or parts[0] == "/"
                or ".." in parts
                or "\\" in entry.filename
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise ValueError("Unsafe member in the archive")
            stop = parts.index(export) + 1
            rest = parts[stop:]
            if not rest or "/".join(rest[:2]) not in KEYS:
                continue
            origin = parts[:stop]
            selected = selected or origin
            if origin != selected:
                raise ValueError("Ambiguous duplicate Zarr export")
            size += entry.file_size
            if size > 1_000_000_000:
                raise ValueError("State-only payload unexpectedly larger than 1 GB")
            out = dest.joinpath(*rest)
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, out.open("xb") as target:
                shutil.copyfileobj(src, target)
    if not selected:
        raise ValueError(f"Missing {export} in archive. Inspect the dataset revision.")


def source_dir(path: Path, export: str):
    matches = (
        [path]
        if path.name == export
        else [d for d in path.rglob(export) if d.is_dir() and "__MACOSX" not in d.parts]
    )
    if len(matches) != 1:
        raise ValueError(f"Need exactly one {export}, found {len(matches)}")
    return matches[0]


def array_hashes(directory: Path):
    # Hash selected bytes only for a local unpacked directory.
    return digest(
        {
            str(f.relative_to(directory)): sha256(f)
            for key in KEYS
            for f in sorted((directory / key).rglob("*"))
            if f.is_file()
        }
    )


def _read(directory: Path, key: str):
    import zarr

    path = directory / key
    metadata = read_json(path / ".zarray")
    # Only numerical arrays with ordinary fixed-width storage are allowed.
    if metadata.get("zarr_format") != 2 or metadata.get("filters"):
        raise ValueError(f"Unexpected Zarr array filters in {key}")
    if (metadata.get("compressor") or {}).get("id") not in {None, "blosc", "zstd", "zlib", "gzip"}:
        raise ValueError(f"Unexpected storage codec for {key}")
    if not isinstance(metadata["dtype"], str) or math.prod(metadata["shape"]) > 10_000_000:
        raise ValueError(f"Unexpected state-only dimensions of {key}")
    a = zarr.open_array(str(path), mode="r")
    if a.dtype.kind not in "iuf" or a.nchunks_initialized != a.nchunks:
        raise ValueError(f"Non-numeric or incomplete Zarr array {key}")
    return a[:]


def split(total: int, n_train: int, seed: int):
    import numpy as np

    order = np.random.default_rng(seed).permutation(total).tolist()
    train, val = sorted(order[:n_train]), sorted(order[n_train:])
    validate_split(train, val, total)
    return train, val


def convert(directory: Path, out: Path, cfg):
    import numpy as np

    from .records import continuous, save_arrays
    from .sim import geometric_contact

    ends = _read(directory, "meta/episode_ends")
    if (
        ends.ndim != 1
        or ends.dtype.kind not in "iu"
        or not len(ends)
        or np.any(np.diff(np.r_[0, ends]) < 2)
    ):
        raise ValueError("Need strictly increasing episode ends with real transitions")
    if len(ends) != cfg["episodes"]:
        raise ValueError(
            f"Found {len(ends)} episodes, expected {cfg['episodes']}. "
            "Check export and freeze a new, explicit data config if appropriate."
        )
    train, val = split(len(ends), cfg["train_count"], cfg["split_seed"])
    states = _read(directory, "data/state")
    actions = _read(directory, "data/action")
    n = int(ends[-1])
    if states.shape != (n, 5) or actions.shape != (n, 2):
        raise ValueError("Need state [pusher xy, T xy, T angle] and applied target xy per step")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite recorded observations or commands")
    if np.any((actions < 0) | (actions > 512)):
        raise ValueError("Recorded targets outside [0,512]^2. Check units, do not clip the data.")
    contacts = None
    if (directory / "data/n_contacts/.zarray").is_file():
        contacts = _read(directory, "data/n_contacts")
        if (
            contacts.shape not in {(n,), (n, 1)}
            or not np.isfinite(contacts).all()
            or np.any(contacts < 0)
            or not np.all(contacts == np.floor(contacts))
        ):
            raise ValueError("Invalid recorded contact counts")
        contacts = contacts.reshape(-1)
    files = {}
    start = 0
    for i, stop in enumerate(ends.tolist()):
        obs = states[start:stop].astype(np.float64, copy=True)
        raw_angle = obs[:, 4].copy()
        obs[:, 4] = continuous(raw_angle)
        counts = contacts[start:stop] if contacts is not None else np.full(len(obs), -1)
        contact = counts > 0 if contacts is not None else geometric_contact(obs)
        steps = np.arange(stop - start)
        rel = f"episodes/{i}.npz"
        save_arrays(
            out / rel,
            obs=obs,
            raw_angle=raw_angle,
            actions=actions[start:stop].astype(np.float64),
            contact=contact,
            n_contacts=counts,
            episode_id=i,
            step=steps,
            time_s=steps / 10.0,
        )
        files[rel] = sha256(out / rel)
        start = stop
    return dict(
        train=train,
        val=val,
        files=files,
        episode_ends=ends.tolist(),
        obs_dtype=str(states.dtype),
        action_dtype=str(actions.dtype),
        contact_source="n_contacts" if contacts is not None else "geometry",
        split="new whole-episode permutation with numpy.default_rng",
        timing="10Hz observation then absolute target; last successor absent",
        N_policy=1,
        N_WM=len(train),
    )


def prepare(args):
    started = time.time()
    cfg = read_json(args.config)
    validate_config(cfg)
    root = args.root
    out = root / "dataset"
    if (out / "COMPLETE.json").exists():
        existing = dataset(root)
        identity = existing["identity"]
        if (
            identity["cfg"] != cfg
            or (args.sha256 and args.sha256 != identity["source_sha256"])
            or (args.download and identity["source"] != "download")
        ):
            raise ValueError(
                "Dataset already frozen under a different protocol. Use a fresh --root."
            )
        if args.source:
            supplied = (
                sha256(args.source)
                if args.source.is_file()
                else array_hashes(source_dir(args.source, cfg["export"]))
            )
            if supplied != identity["source_sha256"]:
                raise ValueError("Source differs from frozen copy")
        return existing
    path = fetch(root, cfg["source"]) if args.download else args.source
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        if path.is_file():
            checksum = sha256(path)
            if args.sha256 and args.sha256 != checksum:
                raise ValueError("Wrong archive checksum")
            directory = Path(tmp)
            extract(path, directory, cfg["export"])
            source = "download" if args.download else "local_zip"
        else:
            directory = source_dir(path, cfg["export"])
            checksum = array_hashes(directory)
            if args.sha256 and args.sha256 != checksum:
                raise ValueError("Wrong extracted-array checksum")
            source = "local_zarr"
        contents = convert(directory, out, cfg)
    identity = dict(
        contents,
        source=source,
        source_sha256=checksum,
        cfg=cfg,
        version=version_info(("numpy", "zarr", "numcodecs")),
    )
    return commit(
        out, identity, {"run": provenance(started), "trusted_digest_supplied": bool(args.sha256)}
    )
