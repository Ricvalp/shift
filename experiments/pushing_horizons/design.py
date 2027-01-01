"""Verify frozen inputs without loading a checkpoint or running dynamics."""

from argparse import Namespace
from importlib.metadata import version
from pathlib import Path

from experiments.pushing_seeds import _verify
from rechunk.io import code_id, digest, read_json, sha256, versions
from rechunk.recovery import cli, pushing

SEEDS = tuple(range(3321, 3326))
CELLS = ("exact", "standard", "multistep")
SPLITS = ("controlled", "natural", "nominal")
# Keys are the original policy names. Keep the two matched populations separate.
POLICIES = (
    "Continued BC",
    "ReCHUNK",
    "Shooting",
    "Direct",
    "Matched PATCH",
    "Matched shooting",
    "Paired lift",
    "Paired direct",
)
PAIRS = (
    ("ReCHUNK", "Continued BC"),
    ("Shooting", "Continued BC"),
    ("Direct", "Continued BC"),
    ("ReCHUNK", "Shooting"),
    ("Matched PATCH", "Matched shooting"),
    ("ReCHUNK", "Direct"),
    ("Paired lift", "Paired direct"),
)
DISPLAY = {
    "ReCHUNK": "PATCH",
    "Paired lift": "PATCH (vs direct)",
    "Paired direct": "Matched direct",
}


def slug(name):
    return name.lower().replace(" ", "-")


def original(directory, seed):
    return directory / f"pushing-shooting-{seed}"


def validate_cohorts(cohorts):
    for name in POLICIES:
        c = cohorts[name]
        ids = c["ids"]
        if (
            c["policy"] != name
            or c["fallback"]
            or ids != sorted(set(ids))
            or bool(ids) != (name != "Continued BC")
        ):
            raise ValueError(f"Missing, mismatched or fallback cohort for {name}")
    for method, left, right in (
        ("Shooting", "Matched PATCH", "Matched shooting"),
        ("Direct", "Paired lift", "Paired direct"),
    ):
        expected = sorted(set(cohorts["ReCHUNK"]["ids"]) & set(cohorts[method]["ids"]))
        if cohorts[left]["ids"] != expected or cohorts[right]["ids"] != expected:
            raise ValueError(f"Incorrect shared proposals for {method}")


def check_groups(groups, cfg):
    """The handoff time, batch shape and row order all matter for the inference RNG."""
    phases = {"nominal": 0, **{p: t + cfg["K"] for p, t in cfg["phases"].items()}}
    if len(groups) != len(phases) or {g[0] for g in groups} != phases.keys():
        raise ValueError("Missing or repeated phase")
    for group, q, rows in groups:
        draws = range(cfg["repeats"])
        if group == "nominal":
            expected = [("nominal", "reset", i, None, None) for i in draws]
        else:
            expected = [
                ("controlled", group, i, dx, dy)
                for dx in cfg["offsets"]
                for dy in cfg.get("offsets_y", cfg["offsets"])
                for i in draws
            ]
            if "offsets_y" in cfg and 0 not in cfg["offsets_y"]:
                expected.extend(("zero", group, i, 0, 0) for i in draws)
            expected.extend(("natural", group, i, None, None) for i in draws)
        observed = [(r["type"], r["phase"], r["draw"], r.get("dx"), r.get("dy")) for r in rows]
        if q != phases[group] or observed != expected:
            raise ValueError(f"Wrong handoff or reordered draws in {group}")


def source_info(path, fit, cfg, code, deps):
    m = read_json(path / "manifest.json")
    expected = {
        "experiment": "pushing",
        "profile": "full",
        "seed": fit,
        "device": "cpu",
        "code": code,
        "dependencies": deps,
        "cfg": cfg,
        "cells": dict(cli.cells("pushing", cfg)),
    }
    if digest({k: v for k, v in m.items() if k != "reuse"}) != digest(expected):
        raise ValueError(f"Wrong source, protocol or environment at {path}")
    lineage = _verify(path, m)
    base = read_json(path / "base/DONE.json")["files"]
    check_groups(read_json(path / "base/handoffs.json"), cfg)
    lineage.update(data=base["data.npz"], handoffs=base["handoffs.json"])
    bc = set()
    for cell in CELLS:
        folder = path / cell
        files = read_json(folder / "DONE.json")["files"]
        if files["handoffs.json"] != base["handoffs.json"]:
            raise ValueError(f"Changed handoffs in {folder}")
        cohorts = {}
        for policy in POLICIES:
            rel = f"students/{slug(policy)}"
            needed = {"cohort.json", "policy.pt", *(f"eval-{i}.npz" for i in range(4))}
            if not all(f"{rel}/{f}" in files for f in needed):
                raise ValueError(f"Incomplete source for {folder / rel}")
            cohorts[policy] = read_json(folder / rel / "cohort.json")
        validate_cohorts(cohorts)
        bc.add(files["students/continued-bc/policy.pt"])
    if len(bc) != 1:
        raise ValueError(f"Different continued BC controls for seed {fit}")
    return lineage


def design(stage, directory, seeds):
    opts = Namespace(
        task="pushing",
        profile="full",
        shooting=True,
        config=None,
        seed=3321,
        workers=1,
        device="cpu",
    )
    cfg = cli.resolve(opts, pushing)
    deps = dict(versions(), pillow=version("pillow"))
    code = code_id()
    inputs = {str(s): source_info(original(directory, s), s, cfg, code, deps) for s in seeds}
    if len({v["data"] for v in inputs.values()}) != 1:
        raise ValueError("Different training data across seeds")
    here = Path(__file__).parent
    names = ["__init__.py", "__main__.py", "design.py", "metrics.py"]
    names += ["frozen.py", "report.py"] if stage == "stage1" else ["stage2.py", "k8.json"]
    extension = {name: sha256(here / name) for name in names}
    extension["pushing_seeds.py"] = sha256(here.parent / "pushing_seeds.py")
    return {
        "schema": 1,
        "stage": stage,
        "seeds": list(seeds),
        "source": str(directory.resolve()),
        "sources": inputs,
        "source_cfg": cfg,
        "code": code,
        "dependencies": deps,
        "extension": extension,
        "horizons": [4, 8, 2] if stage == "stage1" else [8],
    }


def verify_code(plan):
    here = Path(__file__).parent
    if code_id() != plan["code"] or any(
        sha256((here.parent if name == "pushing_seeds.py" else here) / name) != checksum
        for name, checksum in plan["extension"].items()
    ):
        raise ValueError("Study source changed since the plan was created")


def identity(plan, fit, k):
    source = plan["sources"][str(fit)]
    parents = dict(source["checksums"])
    info = {
        "experiment": "pushing",
        "profile": "full",
        "seed": fit,
        "device": "cpu",
        "group": f"pushing-frozen-{digest(plan)[:10]}",
        "cell": f"eval-k{k}",
        "cfg": plan["source_cfg"],
        "eval_k": k,
        "cells": {f"eval-k{k}": {"kind": "frozen"}},
        "dependencies": plan["dependencies"],
        "code": plan["code"],
        "study": digest(plan),
        "source_manifest": source["manifest"],
        "rng_pairing": "by policy call within phase",
    }
    return digest([info, parents]), info, parents
