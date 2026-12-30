"""Pendulum student study. See docs/pendulum_students.md for the staged runbook."""

import argparse
import json
import os
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"

from . import design as d


def parse(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "stages",
        nargs="+",
        choices=d.STAGES,
        help="Use diagnose separately. Append report to include figures.",
    )
    p.add_argument(
        "--out", type=Path, help="New root per profile. Use a separate root for diagnostics."
    )
    p.add_argument("--source", type=Path, default=Path("runs/boundary-full"))
    p.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    p.add_argument(
        "--seeds", type=int, nargs="+", help="Subset of the profile's predetermined fit seeds"
    )
    p.add_argument(
        "--blocks",
        type=int,
        choices=d.BLOCKS,
        nargs="+",
        help="Correction lengths B, equal to H in 1D",
    )
    p.add_argument(
        "--prefixes",
        type=int,
        choices=[1, 4],
        nargs="+",
        help="Execute K predicted actions in 1D before replanning",
    )
    p.add_argument(
        "--pools", choices=d.POOLS, nargs="+", help="Label cohorts to train. Defaults to both."
    )
    p.add_argument(
        "--arms",
        choices=d.ARMS,
        nargs="+",
        help="Add these arms to base and continued BC. Defaults to all.",
    )
    p.add_argument("--workers", type=int, default=1, help="Parallel single-threaded CPU jobs")
    p.add_argument(
        "--baseline-only", action="store_true", help="1C.0 on the original BC without refitting"
    )
    p.add_argument(
        "--resume", action="store_true", help="Reuse verified outputs and restore interrupted fits"
    )
    p.add_argument(
        "--plan",
        action="store_true",
        help="Preview exact task names and maximum work, without execution",
    )
    p.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--no-figures", action="store_true", help="Tables and report only")
    g.add_argument("--paper", action="store_true", help="Export with LaTeX and verify PDF fonts")
    p.add_argument(
        "--task", help="Inspect or publish a saved task by exact ID. Publish defaults to LATEST."
    )
    a = p.parse_args(argv)
    stages = set(a.stages)
    diagnostic = "diagnose" in stages
    study = bool(stages & {"single", "chunk", "diagnose"})
    if not a.out and not a.plan:
        p.error("Specify --out")
    if len(stages) != len(a.stages) or (stages & {"publish", "inspect"} and len(stages) > 1):
        p.error("Use inspect and publish individually and avoid duplicate stages")
    if diagnostic and stages & {"single", "chunk"}:
        p.error("Use a separate run for diagnostics")
    if "report" in stages and a.stages[-1] != "report":
        p.error("Put report last")
    if "publish" in stages and a.wandb == "disabled":
        p.error("Publishing requires explicit --wandb offline or online")
    if a.task and not stages & {"inspect", "publish"}:
        p.error("--task is for inspect or publish")
    if a.plan and not study:
        p.error("Use --plan with diagnose, single or chunk")
    if a.workers < 1:
        p.error("Use a positive number of workers")
    if a.baseline_only and (not diagnostic or a.seeds):
        p.error("--baseline-only uses only the historical policy in diagnose")
    if not study and a.seeds:
        p.error("--seeds selects training tasks only")
    if not stages & {"single", "chunk"} and any((a.blocks, a.arms, a.pools)):
        p.error("Correction arms are specific to single or chunk")
    if a.prefixes and "chunk" not in stages:
        p.error("--prefixes applies to chunk only")
    if (a.no_figures or a.paper) and "report" not in stages:
        p.error("Figure options require report")
    if a.seeds and not set(a.seeds) <= set(d.settings(a.profile, diagnostic)["seeds"]):
        p.error("Choose seeds within the requested profile. See --plan for the available seeds")
    for x in (a.blocks, a.prefixes, a.seeds, a.arms, a.pools):
        if x and len(set(x)) != len(x):
            p.error("Duplicate filter entries")
    a.blocks = a.blocks or [64]
    a.prefixes = a.prefixes or [4]
    a.arms = a.arms or list(d.ARMS)
    a.pools = a.pools or list(d.POOLS)
    return a


def main(argv=None):
    args = parse(argv)
    if args.plan:
        print(json.dumps(d.preview(args), indent=2))
    else:
        from .runner import run

        run(args)


if __name__ == "__main__":
    main()
