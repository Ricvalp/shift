"""Seed-parallel scheduler with a reporting barrier after each execution interval."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from rechunk import tracking
from rechunk.artifacts import lock, stamp
from rechunk.io import read_json, write_json

from . import design

MODULE = "experiments.pushing_horizons"


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("stage1", "stage2"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--source", type=Path, default=Path("runs"), help="Parent of the five K=4 runs"
    )
    cli.add_argument("--seeds", type=int, nargs="+", choices=design.SEEDS, default=design.SEEDS)
    cli.add_argument("--workers", type=int, default=5, help="Concurrent single-threaded fit seeds")
    cli.add_argument("--wandb", choices=tracking.MODES)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--plan", action="store_true", help="Verify inputs and print plan only")
    cli.add_argument(
        "--through", type=int, choices=(4, 8, 2), help="Stop Stage 1 after this report"
    )
    args = cli.parse_args(argv)
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        cli.error("Use positive workers and unique fit seeds")
    if args.stage == "stage2" and args.through is not None:
        cli.error("--through is only for stage1")
    args.seeds = sorted(args.seeds)
    args.mode = tracking.mode(args)
    for fit in design.SEEDS:
        src = design.original(args.source, fit).resolve()
        out = args.out.resolve()
        if out.is_relative_to(src) or src.is_relative_to(out):
            cli.error("Keep output separate from the archived runs")
    return args


def commands(args, k):
    from . import stage2

    if args.stage == "stage2":
        return {s: stage2.command(args.out, s, args.mode, args.resume) for s in args.seeds}
    return {
        s: [
            sys.executable,
            "-B",
            "-u",
            "-m",
            MODULE,
            "_frozen",
            str(args.out),
            str(s),
            str(k),
            args.mode,
            *(["--resume"] if args.resume else []),
        ]
        for s in args.seeds
    }


def _schedule(jobs, limit, changed):
    """One single-threaded process per seed. Preserve successful siblings on failure."""
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    pending, running, exits = list(jobs), {}, {}
    try:
        while pending or running:
            while pending and len(running) < limit:
                fit = pending.pop(0)
                running[fit] = subprocess.Popen(jobs[fit], env=env)
                print(f"Seed {fit} · pid {running[fit].pid}", flush=True)
                changed(list(running), dict(exits))
            for fit, worker in list(running.items()):
                code = worker.poll()
                if code is not None:
                    exits[fit] = code
                    del running[fit]
                    print(f"Seed {fit} · exit {code}", flush=True)
                    changed(list(running), dict(exits))
            if running:
                time.sleep(1)
    finally:
        for worker in running.values():
            if worker.poll() is None:
                worker.terminate()
        for worker in running.values():
            worker.wait()
    failed = [s for s, code in exits.items() if code != 0]
    if failed:
        raise RuntimeError(f"Failed seeds {failed}. Inspect logs and resume the same command.")


def _worker(args):
    from .frozen import run

    root, fit, k, mode, *flags = args
    root, fit, k = Path(root), int(fit), int(k)
    plan = read_json(root / "manifest.json")
    if (
        plan["stage"] != "stage1"
        or fit not in plan["seeds"]
        or k not in plan["horizons"]
        or mode not in tracking.MODES
        or flags not in ([], ["--resume"])
    ):
        raise ValueError("Worker is outside the frozen study design")
    design.verify_code(plan)
    tracking.preflight(mode)
    run(root, plan, fit, k, mode, bool(flags))


def execute(args):
    from . import report, stage2

    plan = design.design(args.stage, args.source, args.seeds)
    sequence = plan["horizons"]
    if args.through is not None:
        sequence = sequence[: sequence.index(args.through) + 1]
    if args.plan:
        print(
            json.dumps(
                {
                    "manifest": plan,
                    "workers": args.workers,
                    "commands": {k: commands(args, k) for k in sequence},
                },
                indent=2,
            )
        )
        return
    tracking.preflight(args.mode)
    root = args.out
    with lock(root):
        manifest = root / "manifest.json"
        if manifest.exists():
            if not args.resume or read_json(manifest) != plan:
                raise ValueError("Resume requires --resume and an identical study")
        elif any(f.name != ".lock" for f in root.iterdir()):
            raise ValueError("Choose a fresh study directory")
        else:
            write_json(manifest, plan)
        done = []
        status = root / "progress.json"
        for k in sequence:
            design.verify_code(plan)
            print(f"{stamp()} · {args.stage} K={k} · {args.mode} tracking", flush=True)

            def update(running, exits, error=None, k=k):
                write_json(
                    status,
                    {
                        "updated": stamp(),
                        "completed": done,
                        "current": k,
                        "running": running,
                        "exits": exits,
                        "error": error,
                    },
                )

            try:
                _schedule(commands(args, k), args.workers, update)
                design.verify_code(plan)
                if args.stage == "stage1":
                    report.collect(root, plan, k)
                    folder = root / f"k{k}"
                else:
                    for s in args.seeds:
                        stage2.validate(root, s, design.original(args.source, s))
                    stage2.report(root, args.seeds)
                    folder = root
            except BaseException as exc:
                info = read_json(status) if status.exists() else {}
                update([], info.get("exits", {}), type(exc).__name__)
                raise
            done.append(k)
            print(f"{stamp()} · Read {folder / 'report/report.md'}", flush=True)
        write_json(
            status,
            {
                "updated": stamp(),
                "completed": done,
                "running": [],
                "current": None,
                "pending": [k for k in plan["horizons"] if k not in done],
            },
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_frozen"]:
        _worker(sys.argv[2:])
    else:
        execute(arguments())
