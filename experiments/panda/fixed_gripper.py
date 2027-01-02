"""Re-solve a frozen Panda proposal bank with the demonstrated gripper schedule."""

import argparse
import os
from pathlib import Path

from experiments.peano import design, slurm, state
from rechunk.io import digest, sha256

from . import study
from .study_protocol import FAMILIES


def inspect_parent(source, software):
    """Read the old collection and its ancestors without trying to resume old code."""
    parent = state.load(source)
    cfg = parent["config"]
    profile = cfg["profile"]
    if cfg["study"] != "panda" or profile not in ("pilot", "smoke"):
        raise ValueError("Expected the original Panda pilot or a local smoke fixture")
    expected = study.configuration(profile, "disabled", False)
    for k in (
        "inputs",
        "seeds",
        "episode",
        "base_steps",
        "train_times",
        "train_draws",
        "radius_mm",
        "teacher",
        "shards",
    ):
        if cfg[k] != expected[k]:
            raise ValueError(f"Different source protocol or inputs: {k}")
    deps = parent["software"]["dependencies"]
    for k in ("numpy", "scipy", "mujoco", "mujoco-mjx", "jax", "jaxlib"):
        if not deps.get(k) or deps[k] != software["dependencies"].get(k):
            raise ValueError(f"Restore the pilot version of {k} for the paired comparison")
    receipts = state.verify(source, parent, keys=["collection"], full=True, require_all=True)
    fit = cfg["seeds"][0]
    required = {"audit", f"base/s{fit}", "collection"}
    required.update(
        f"teacher/s{fit}/{family}/{i}" for family in FAMILIES for i in range(cfg["shards"])
    )
    if set(receipts) != required:
        raise ValueError("Incomplete source collection ancestry")
    study.require_audit(source)
    identity = dict(
        root=str(source),
        run_id=parent["run_id"],
        receipt=receipts["collection"],
        bank_sha256=sha256(source / f"collection/s{fit}.json"),
    )
    return identity, cfg


def graph(cfg):
    """One native reconstruction, CPU-only solver shards, then one paired report."""
    fit = cfg["seeds"][0]
    stages = [
        dict(
            name="inputs",
            after=[],
            gpu=False,
            tasks=[dict(id=f"inputs/s{fit}", stage="inputs", fit=fit)],
        ),
        dict(
            name="teacher",
            after=["inputs"],
            gpu=False,
            mjx=True,
            tasks=[
                dict(
                    id=f"teacher/s{fit}/{family}/{i}",
                    stage="teacher",
                    fit=fit,
                    family=family,
                    shard=i,
                )
                for family in FAMILIES
                for i in range(cfg["shards"])
            ],
        ),
        dict(
            name="report",
            after=["teacher"],
            gpu=False,
            tasks=[dict(id="report", stage="report", fit=fit)],
        ),
    ]
    design.validate(stages)
    return stages


def build(source, root, *, wandb, max_parallel):
    source, root = source.resolve(), root.resolve()
    if source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("Choose a new diagnostic directory separate from the source run")
    if max_parallel < 1:
        raise ValueError("Choose positive concurrency")
    software = design.software()
    identity, parent = inspect_parent(source, software)
    if parent["profile"] == "smoke" and wandb != "disabled":
        raise ValueError("Keep the smoke fixture offline with tracking disabled")
    cfg = {
        k: parent[k]
        for k in (
            "study",
            "seeds",
            "shards",
            "episode",
            "teacher",
            "inputs",
            "train_times",
            "train_draws",
        )
    }
    cfg.update(
        fixed_source=identity,
        profile="fixed-gripper-" + parent["profile"],
        project=os.environ.get("WANDB_PROJECT") or parent["project"],
        wandb=wandb,
    )
    plan = dict(
        schema=design.SCHEMA,
        config=cfg,
        stages=graph(cfg),
        software=software,
        slurm=dict(cpu_partition="gpuq", cpu_workers=1, max_parallel=max_parallel),
    )
    return dict(plan, run_id=digest(plan))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "run", "submit", "resume", "status"):
        p = sub.add_parser(action)
        p.add_argument("--out", type=Path, required=True)
        if action in ("plan", "run", "submit"):
            p.add_argument("--source", type=Path, required=True)
            p.add_argument("--max-parallel", type=int, default=12)
            p.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
        if action == "status":
            p.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    os.environ["JAX_PLATFORMS"] = "cpu"
    if args.action in ("status", "resume"):
        saved = state.load(root, check_source=args.action == "resume")
        if "fixed_source" not in saved["config"]:
            parser.error("Expected a fixed-gripper diagnostic output")
        if args.action == "status":
            return slurm.status(root, args.verify)
        if (root / "logs").is_dir():
            return slurm.submit(root, through="report")
        return study.local(root, None, "report", fixed_gripper=True)
    plan = build(args.source, root, wandb=args.wandb, max_parallel=args.max_parallel)
    if args.action == "plan":
        return slurm.describe(plan)
    if args.action == "run":
        return study.local(root, plan, "report", fixed_gripper=True)
    if plan["config"]["profile"] != "fixed-gripper-pilot":
        parser.error("The smoke fixture is local only")
    slurm.submit(root, plan, through="report")


if __name__ == "__main__":
    main()
