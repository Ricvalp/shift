"""Import frozen inputs from a completed Experiment 1B run, keeping it read-only."""

from pathlib import Path
from shutil import copyfile

from ..artifacts import receipt
from ..io import atomic, digest, read_json, sha256

# The pilot and full runs completed before shooting was implemented. Keep
# the regular resume check strict. Only this importer accepts that revision.
_ORIGINAL_CODE = "43d70a1ba6c968b617020cf76dd9c061b036531ac376d1f12b39188dc05c634a"
_WORLD_INPUTS = ("model.pt", "learning.csv", "validation.json")
_INPUTS = {
    "base": ("data.npz", "policy.pt", "proposals.json", "handoffs.json", "learning.csv"),
    "exact": (),
    "standard": _WORLD_INPUTS,
    "multistep": _WORLD_INPUTS,
}


def _separate(source, root):
    source, root = source.resolve(), root.resolve()
    if source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("Reuse source and output must be separate, non-nested directories")


def inspect_source(source: Path, root: Path, meta: dict) -> dict:
    """Verify all parent links and receipts and bind the comparison to their contents."""
    _separate(source, root)
    if meta["experiment"] != "pushing" or not {"restarts", "lm_steps"} <= meta["cfg"].keys():
        raise ValueError("Reuse requires the pushing shooting comparison")
    old = read_json(source / "manifest.json")
    if old["code"] not in {_ORIGINAL_CODE, meta["code"]}:
        raise ValueError("Unsupported pushing source code revision")
    # Compare canonical JSON including types and every non-shooting setting.
    cfg = {k: v for k, v in meta["cfg"].items() if k not in ("restarts", "lm_steps")}
    if digest(old) != digest(dict(meta, code=old["code"], cfg=cfg)):
        raise ValueError("Source must be a matching pre-shooting run with identical settings")

    manifest = digest(old)
    group = f"pushing-{old['profile']}-{manifest[:10]}"
    checksums, files = {}, {}
    for name in ("base", *old["cells"]):
        if name not in _INPUTS or (source / name).is_symlink() or (root / name).is_symlink():
            raise ValueError(f"Invalid reuse stage {name}")
        parents = {} if name == "base" else {"base": checksums["base"]}
        ident = digest([dict(old, group=group, cell=name), parents])
        done = receipt(source / name, ident)
        if done["parents"] != parents:
            raise ValueError(f"Stale reuse parent for {name}")
        if not set(_INPUTS[name]) <= done["files"].keys():
            raise ValueError(f"Missing required inputs in {name} receipt")
        checksums[name] = done["checksum"]
        files[name] = {file: done["files"][file] for file in _INPUTS[name]}
    return dict(manifest=manifest, code=old["code"], checksums=checksums, files=files)


def import_inputs(source: Path, reuse: dict, name: str, out: Path) -> None:
    """Install inputs atomically. Retries verify any previously installed files."""
    _separate(source, out)
    for file in _INPUTS[name]:
        expected = reuse["files"][name][file]
        dest = out / file
        if dest.is_symlink():
            raise ValueError(f"Cannot import into a symbolic link {dest}")
        if dest.exists():
            if sha256(dest) != expected:
                raise ValueError(f"Corrupt imported input {dest}")
            continue
        with atomic(dest) as tmp:
            copyfile(source / name / file, tmp)
            if sha256(tmp) != expected:
                raise ValueError(f"Source input changed since verification: {name}/{file}")
