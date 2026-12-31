"""Read-only linkage to the completed clean, eight-demo 1A archive."""

import csv
import json
from importlib.metadata import version
from pathlib import Path

from experiments.boundary import history
from experiments.boundary.design import default_cfg
from rechunk.artifacts import receipt
from rechunk.io import ROOT, code_id, digest, read_json, sha256, versions

CCIL = "ccil-n8-expert"
# The historical checkout (919edf6) predates the pushing extension. Its
# Pendulum solver, dynamics, training and replay code still match byte for byte.
HISTORICAL = "43d70a1ba6c968b617020cf76dd9c061b036531ac376d1f12b39188dc05c634a"
PENDULUM_LOGIC = "b003e06217a273eaa81b73987bc3cd843d317fbd5caf2513e51a37891586bbd1"


def compatible(original, current):
    if original == current:
        return True
    paths = list((ROOT / "rechunk/geometry").glob("*.py"))
    paths.extend(
        ROOT / "rechunk/recovery" / f"{m}.py"
        for m in ("pendulum", "pendulum_learning", "swing", "transport", "diagnostics")
    )
    return (
        original == HISTORICAL
        and digest({str(p.relative_to(ROOT)): sha256(p) for p in paths}) == PENDULUM_LOGIC
    )


def source_inputs(root, profile):
    src, bank, data = history.master(root)
    original = src["manifest"]
    cfg = default_cfg(3321)
    deps = dict(versions(), pillow=version("pillow"))
    current = code_id()
    if (original["profile"], original["device"], original["seed"]) != ("full", "cpu", 3321):
        raise ValueError("Expected the original full 1A CPU experiment with seed 3321")
    if original["cfg"] != cfg or not compatible(original["code"], current):
        raise ValueError("Incompatible Pendulum protocol or source code")
    for package in ("python", "numpy", "scipy", "torch"):
        if deps[package] != original["dependencies"][package]:
            raise ValueError(f"Different {package} version from the frozen run")
    parents = {"base": src["parents"]["base"]}
    ident = digest([dict(original, cell=CCIL), parents])
    path = root / CCIL
    rec = receipt(path, ident)
    required = {
        "attempts.csv",
        "model.pt",
        "fit.json",
        "bank.json",
        "data.npz",
        "candidates.jsonl",
        "condition.json",
        "run.json",
    }
    if rec["parents"] != parents or not required <= rec["files"].keys():
        raise ValueError("Incomplete CCIL inputs or wrong frozen parent")
    cell = dict(kind="ccil", count=8, noise=0)
    condition = dict(cell=cell, resolved=dict(cfg, draw_anchors=cfg["anchors"]))
    if (
        original["cells"][CCIL] != cell
        or read_json(path / "condition.json") != condition
        or read_json(path / "run.json")["id"] != ident
    ):
        raise ValueError("Expected the clean eight-demo CCIL model")
    fit = read_json(path / "fit.json")
    if (fit["kind"], fit["seed"], fit["final"]["updates"], fit["selection"]) != (
        "ccil",
        original["seed"],
        cfg["wm_updates"],
        "last",
    ):
        raise ValueError("Wrong CCIL fit budget or checkpoint selection")
    training = history.fingerprints(history.load_arrays(path / "data.npz"))
    if src["arrays"] != training or src["bank"] != digest(read_json(path / "bank.json")):
        raise ValueError("CCIL training, validation or query bank differs from the reference")
    starts = bank["starts"]
    if len(starts) != 400 or any(
        s["start"] != i
        or s["anchor"] != i // 8
        or s["episode_id"] != data["train_ids"][s["episode"]]
        for i, s in enumerate(starts)
    ):
        raise ValueError("Expected the ordered 400-start reference")
    if profile == "check":
        bank = dict(bank, starts=starts[:8])
    extension = Path(__file__).parent
    files = [*extension.glob("*.py"), *(extension.parent / "boundary").glob("*.py")]
    lineage = dict(
        path=src["path"],
        group=original["group"],
        code=original["code"],
        manifest=sha256(root / "manifest.json"),
        parents={**src["parents"], CCIL: rec["checksum"]},
        bank=src["bank"],
        bc=src["checkpoint"],
        ccil=rec["files"]["model.pt"],
        candidates=rec["files"]["candidates.jsonl"],
        attempts=rec["files"]["attempts.csv"],
    )
    meta = dict(
        schema=1,
        experiment="pendulum",
        profile=profile,
        device="cpu",
        seed=original["seed"],
        code=current,
        dependencies=deps,
        cfg=cfg,
        source=lineage,
        extension={str(p.relative_to(ROOT)): sha256(p) for p in files},
        cells={f"learned-{kind}": dict(kind=kind, count=8, noise=0) for kind in cfg["kinds"]},
        comparison=dict(
            starts=len(bank["starts"]),
            bank=digest(bank),
            target="recorded",
            D=3.0,
            C=3.0,
            S=3.0,
            restarts="first model-valid",
            bootstrap_selection=False,
        ),
    )
    meta["group"] = f"pendulum-learned-{profile}-{digest(meta)[:10]}"
    return meta, bank, data


def baseline_rows(path, n_starts, expected):
    """Read an immutable journal without opening it in append/repair mode."""
    if sha256(path) != expected:
        raise ValueError("Changed CCIL baseline journal")
    rows = []
    with path.open() as f:
        for i in range(n_starts):
            record = json.loads(next(f, "null"))
            if not record or record["id"] != str(i) or digest(record["value"]) != record["hash"]:
                raise ValueError(f"Invalid archived start {i}")
            for r in record["value"]:
                if r["start"] != i or r["method"] == "constrained":
                    raise ValueError(f"Unexpected archived attempt in start {i}")
                rows.append(r)
        if n_starts == 400 and next(f, None) is not None:
            raise ValueError("Trailing starts in full journal")
    return rows


def frozen_controls(path, expected):
    """Read the archived no-correction branch once per start, independently of any method."""
    if sha256(path) != expected:
        raise ValueError("Changed CCIL attempt table")
    controls = {}
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["base_occupancy"]:
                i, value = int(r["start"]), float(r["base_occupancy"])
                if not 0 <= value <= 1 or controls.setdefault(i, value) != value:
                    raise ValueError(f"Inconsistent frozen BC branch for start {i}")
    if controls.keys() != set(range(400)):
        raise ValueError("Incomplete frozen BC branches")
    return controls
