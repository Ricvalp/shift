"""Submit immutable, dependency-linked arrays. A new submission never replaces a live run."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from rechunk.artifacts import lock
from rechunk.io import ROOT, digest, read_json, write_json
from rechunk.tracking import preflight

from . import design, state

MAX_ARRAY_SIZE = 1001
SCRIPT = ROOT / "hpc" / "peano" / "worker.sbatch"


def _job_prefix(root, plan):
    return f"shift-{plan['run_id'][:8]}-{digest(str(root))[:6]}-"


def describe(plan, done=()):
    cfg = plan["config"]
    print(f"{cfg['study']} {cfg['profile']} · {plan['run_id'][:12]} · {cfg['wandb']} tracking")
    if "paths_lock" in cfg:
        from .paths_lock import describe as describe_lock

        describe_lock(cfg["paths_lock"])
    else:
        print(cfg)
    print(
        "stage             tasks   pending   array elements    CPU / RAM per element     GPU    after"
    )
    for stage in plan["stages"]:
        tasks = stage["tasks"]
        packs = design.batches(stage, plan["slurm"], done)
        pending = sum(map(len, packs))
        jobs = len(packs)
        info = design.resources(stage, plan["slurm"], max(map(len, packs), default=1))
        print(
            f"{stage['name']:17s} {len(tasks):5d}   {pending:7d}   {jobs:14d}    "
            f"{info['cpus']:3d} cores / {info['memory']:3d} GiB   "
            f"{info['gres'] or info['partition']:>10s}    {','.join(stage['after']) or '-'}"
        )


def command(root, plan, stage, selection, file, wait):
    options = plan["slurm"]
    packs = selection["packs"]
    count = len(packs)
    if not 1 <= count <= MAX_ARRAY_SIZE:
        raise ValueError(f"Invalid array length {count}")
    info = design.resources(stage, options, max(map(len, packs)))
    name = _job_prefix(root, plan) + stage["name"]
    log = root / "logs" / "%x-%A_%a"
    cmd = [
        "sbatch",
        "--parsable",
        f"--job-name={name}",
        f"--chdir={ROOT}",
        "--nodes=1",
        "--ntasks=1",
        f"--partition={info['partition']}",
        f"--cpus-per-task={info['cpus']}",
        f"--mem={info['memory']}G",
        f"--time={info['time']}",
        f"--array=0-{count - 1}%{min(count, options['max_parallel'])}",
        f"--output={log}.out",
        f"--error={log}.err",
    ]
    if info["gres"]:
        cmd.append(f"--gres={info['gres']}")
    if wait:
        cmd.extend(["--kill-on-invalid-dep=yes", "--dependency=afterok:" + ":".join(wait)])
    script = SCRIPT.with_name("panda.sbatch") if plan["config"]["study"] == "panda" else SCRIPT
    return cmd + [str(script), str(root), str(file), digest(selection)]


def launch(root, plan, done):
    """Persist each job ID immediately so failures between stages are recoverable."""
    jobs = {}
    folder = root / "submissions"
    folder.mkdir(exist_ok=True)
    attempt = folder / f"{len(list(folder.iterdir())):04d}"
    attempt.mkdir()
    for stage in plan["stages"]:
        name = stage["name"]
        wait = [job for dep in stage["after"] for job in jobs[dep]]
        jobs[name] = []
        packs = design.batches(stage, plan["slurm"], done)
        for start in range(0, len(packs), MAX_ARRAY_SIZE):
            selected = {
                "run_id": plan["run_id"],
                "stage": name,
                "packs": packs[start : start + MAX_ARRAY_SIZE],
            }
            file = attempt / f"{name}-{start}.json"
            write_json(file, selected)
            cmd = command(root, plan, stage, selected, file, wait)
            result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
            job = result.stdout.strip().split(";")[0]
            if not job.isdecimal():
                raise RuntimeError(f"Unexpected sbatch output {result.stdout!r}. Check squeue.")
            jobs[name].append(job)
            write_json(attempt / "jobs.json", jobs)
            print(f"{name} · job {job} · {len(selected['packs'])} element(s)", flush=True)
    return jobs


def history(root):
    return [
        job
        for path in sorted((root / "submissions").glob("*/jobs.json"))
        for ids in read_json(path).values()
        for job in ids
    ]


def _check_idle(root, plan):
    # A launcher can be interrupted between Slurm accepting a job and recording its ID.
    # Check names (including the output root) as well as recorded array masters.
    submitted = set(history(root))
    active = subprocess.run(
        ["squeue", "--noheader", "--me", "--format=%F|%j"],
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.splitlines()
    jobs = set()
    for line in active:
        job, _, name = line.strip().partition("|")
        if job in submitted or name.startswith(_job_prefix(root, plan)):
            jobs.add(job)
    if jobs:
        raise ValueError(f"Still queued/running: {sorted(jobs)}. Check squeue before resuming.")


def _environment(plan):
    panda = plan["config"]["study"] == "panda"
    env = ".venv-panda-mjx" if panda else ".venv"
    if Path.cwd() != ROOT or Path(sys.prefix).resolve() != (ROOT / env).resolve():
        raise ValueError(f"Submit from the repository root using {env}/bin/python")
    if os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Submit from the login node outside an existing job")
    if not shutil.which("sbatch") or not shutil.which("squeue"):
        raise ValueError("Load slurm/slurm/25.05 first")
    deps = plan["software"]["dependencies"]
    extra = ("jax", "jaxlib", "mujoco", "mujoco-mjx") if panda else ("matplotlib",)
    if any(not deps[k] for k in ("torch", "pillow", "numpy", "scipy", *extra)):
        raise ValueError("Install the Peano environment before submission")
    if any(s["gpu"] for s in plan["stages"]) and "+cu128" not in deps["torch"]:
        raise ValueError("The GPU profile needs the pinned Torch build for CUDA 12.8")
    preflight(plan["config"]["wandb"])


def submit(root, plan=None, *, through=None):
    resume = plan is None
    if resume:
        plan = state.load(root, check_source=True)
    if plan["config"]["study"] == "panda" and through is None:
        raise ValueError("Use experiments.panda.study resume with an explicit --through stage")
    for field in ("retry_from", "parent_from", "refit_from"):
        if field in plan["config"]:
            from .pushing_retry import check_output

            check_output(Path(plan["config"][field]), root)
    _environment(plan)
    tracking = (ROOT / "runs" / "tracking").resolve()
    if root.is_relative_to(tracking) or tracking.is_relative_to(root) or "%" in str(root):
        raise ValueError("Choose a dedicated output path separate from W&B, without percent signs")
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    with lock(root):
        if resume:
            _check_idle(root, plan)
        else:
            write_json(root / "plan.json", plan)
        (root / "logs").mkdir(exist_ok=True)
        done = state.verify(root, plan)
        describe(plan, done)
        if through is not None:
            stop = [stage["name"] for stage in plan["stages"]].index(through)
            plan = dict(plan, stages=plan["stages"][: stop + 1])
        if all(t["id"] in done for s in plan["stages"] for t in s["tasks"]):
            print("All tasks verified. No jobs submitted.")
            return
        jobs = launch(root, plan, done)
        print("squeue -j " + ",".join(job for stage in jobs.values() for job in stage))
        if through is None:
            print(f"Report after completion: {root / 'report/report.md'}")
        else:
            print(f"Outputs after completion: {root / through}")


def status(root, verify):
    plan = state.load(root)
    done = state.verify(root, plan, full=verify)
    describe(plan, done)
    jobs = history(root)
    if jobs:
        print("sacct -X -j " + ",".join(jobs) + " --format=JobID,State,ExitCode,Elapsed,NodeList")
    pending = set(state.dependencies(plan)) - done.keys()
    print(f"Completed {len(done)} · outstanding {len(pending)} · full file verification {verify}")
    attempted = [k for k in pending if (root / ".attempts" / k).is_dir()]
    if attempted:
        print(f"Started without a completion receipt ({len(attempted)}): {sorted(attempted)[:10]}")
    if plan["config"]["wandb"] != "disabled":
        issues = [
            k
            for k in done
            if (root / k / "tracking.json").is_file()
            and (r := read_json(root / k / "tracking.json"))["mode"] != "disabled"
            and not r["logged"]
        ]
        if issues:
            print(f"W&B incomplete, see tracking.json for {len(issues)} task(s): {issues[:10]}")
    if not pending:
        print(root / "report/report.md")
    if verify and pending:
        raise SystemExit(1)
