"""Offline sbatch argument construction. Only submit() can talk to Slurm."""

import re
import shlex
import subprocess
from collections import Counter
from pathlib import Path

from . import tracking
from .artifacts import statuses
from .design import GROUPS, STAGES
from .io import code_id, read_json, versions, write_json

DEVICES = {"aiq": "b200", "gpuq": "h200"}


def stage_list(group):
    return GROUPS.get(group, (group,))


def compress(indices):
    result = []
    for i in indices:
        if result and result[-1][1] + 1 == i:
            result[-1][1] = i
        else:
            result.append([i, i])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in result)


def commands(m, stage, indices, args, after=()):
    if not indices:
        return []
    if indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= len(m["rows"][stage]):
        raise IndexError("Invalid manifest indices")
    if args.cap < 1:
        raise ValueError("Nonpositive concurrency")
    partition = args.partition
    cpus, mem, wall = read_json(args.resources)[stage]
    if not re.fullmatch(r"\d+:\d\d:\d\d", wall) or min(cpus, mem) < 1:
        raise ValueError("Invalid resources")
    a = [
        "sbatch",
        "--parsable",
        f"--partition={partition}",
        f"--gres=gpu:{DEVICES[partition]}:1",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={cpus}",
        f"--time={wall}",
        f"--mem={mem}G",
        f"--job-name=rc_{stage}",
    ]
    if after:
        a.append("--dependency=afterok:" + ":".join(after))
    if len(indices) > 1:
        a += [f"--array={compress(indices)}%{args.cap}"]
        pattern, idx = "%x_%A_%a", "array"
    else:
        pattern, idx = "%x_%j", str(indices[0])
    argv = a + [
        f"--output=hpc/logs/{pattern}.out",
        f"--error=hpc/logs/{pattern}.err",
        "hpc/stage.sbatch",
        str(args.manifest),
        stage,
        idx,
        str(args.root),
        str(args.data),
        m["manifest"],
        "resume" if getattr(args, "resume", False) else "new",
    ]
    if stage in tracking.STAGES:
        # Pin the nonsecret mode at submission, including an explicit opt-out.
        argv.append(tracking.mode(args))
    return argv


def job_id(raw):
    match = re.fullmatch(r"(\d+)(?:;[^\s;]+)?", raw.strip())
    if not match:
        raise ValueError(f"Unrecognized Slurm job ID {raw!r}")
    return match[1]


def plan(m, args):
    c = m["cfg"]
    if m["data"] == "UNBOUND":
        print("Unbound software preview. Example commands have a non-executable manifest digest.")
    print("Manifest", m["manifest"], "data", m["data"], "N_policy=1 N_WM=", m["N_WM"])
    counts = {s: len(m["rows"][s]) for s in STAGES}
    cells = len(m["refs"]) * len(c["seeds"])
    handoffs = sum(map(len, m["evaluation"].values())) * len(c["seeds"])
    arms = 22 + 14 * int(c["equal_count"])
    submissions = sum(
        v > 0 and (m["eval_device"] if k == "eval" else m["device"]) != "cpu"
        for k, v in counts.items()
    )
    print("Tasks", counts, "total", sum(counts.values()), "Slurm submissions", submissions)
    print(
        "WM updates",
        counts["wm"] * c["wm_steps"],
        "base updates",
        cells * c["base_steps"],
        "post update upper bound",
        cells * (arms - 1) * c["post_steps"],
        "batch",
        c["batch"],
    )
    print(
        "Label solves",
        cells * (5 * c["proposals"] + 2 * c["screen"] * int(c["fixed_diagnostic"])),
        "screened physical proposals",
        2 * cells * c["screen"],
    )
    print(
        "Reference/seed pairs",
        cells,
        "x proposals",
        c["proposals"],
        "x conditions",
        len(c["conditions"]),
        "x two teachers + CCIL once per draw. Fixed metric screen",
        c["fixed_diagnostic"],
    )
    print(
        "Evaluation slots",
        handoffs,
        "including missing phases, up to",
        arms,
        "policies per slot =",
        handoffs * arms,
        "rollouts before deduplication",
    )
    print("Pulses", c["pulse"], "phases", c["phases"], "axis", c["grid"], "draws", c["draws"])
    for stage, tasks in ((s, m["rows"][s]) for s in STAGES):
        for r in tasks:
            print(
                stage,
                r["index"],
                "seed",
                r["seed"],
                "ref",
                r["ref"],
                "span",
                r["span"],
                "parents",
                *r["parents"],
                "->",
                args.root / r["id"],
            )
        if (m["eval_device"] if stage == "eval" else m["device"]) == "cpu":
            print(
                "Local only:",
                shlex.join(
                    [
                        "python",
                        "-m",
                        "rechunk",
                        "run",
                        str(args.manifest),
                        stage,
                        "--all",
                        "--root",
                        str(args.root),
                        "--data",
                        str(args.data),
                        "--expected-manifest",
                        m["manifest"],
                    ]
                ),
            )
            continue
        argv = commands(m, stage, list(range(len(tasks))), args)
        if argv:
            print("After completed parents:", shlex.join(argv))
    if m["data"] == "UNBOUND":
        print("Software-only preview. No runnable files created.")


def report(m, args):
    s = statuses(m, args.root, "small" if args.small else "full" if args.verify else "quick")
    for stage in STAGES:
        rows = m["rows"][stage]
        print(stage, len(rows), dict(Counter(s[r["id"]] for r in rows)))
        for r in rows:
            state = s[r["id"]]
            if state != "ok" or args.all:
                path = args.root / r["id"]
                print(stage, r["index"], path, state)
                for name in ("progress.json", "FAILED.json"):
                    if (path / name).exists():
                        print(read_json(path / name))
    if (args.small or args.verify) and set(s.values()) != {"ok"}:
        raise SystemExit("Some stages are incomplete or invalid")


def submit(m, args):
    if m["device"] != "cuda:0":
        raise ValueError("Use run for local CPU manifests")
    if m["profile"] == "full" and not args.full:
        raise ValueError("Submission of a full profile requires --full")
    if m["code"] != code_id() or versions() != m["dependencies"]:
        raise ValueError("Changed source or software environment")
    from .pusht import load_selection

    if load_selection(args.data)["fingerprint"] != m["data"]:
        raise ValueError("Wrong selection")
    states = statuses(m, args.root)
    if "eval" in stage_list(args.stage) and m["eval_device"] == "cpu":
        raise ValueError("Submit post alone, then run eval locally")
    jobs = {}
    pending = []
    if not Path("hpc/logs").is_dir():
        raise ValueError("Create hpc/logs from the project root first")
    if args.indices and args.stage not in STAGES:
        raise ValueError("Explicit rows require exactly one stage")
    for stage in stage_list(args.stage):
        tasks = m["rows"][stage]
        indices = list(range(len(tasks))) if not args.indices else sorted(set(args.indices))
        if any(i < 0 or i >= len(tasks) for i in indices):
            raise IndexError(indices)
        indices = [i for i in indices if states[tasks[i]["id"]] != "ok"]
        if not indices:
            print(stage, "no pending rows")
            continue
        after = set()
        for i in indices:
            r = tasks[i]
            state = states[r["id"]]
            if state.startswith("invalid"):
                raise ValueError(f"Stale {stage}/{i}. Investigate before reuse.")
            if state != "missing" and not args.resume:
                raise ValueError("Partial or failed tasks require --resume")
            for p in r["parents"]:
                if p in jobs:
                    after.add(jobs[p])
                elif states[p] != "ok":
                    raise ValueError(f"Missing parent {p} for {stage}/{i}")
        commands(m, stage, indices, args)  # preflight all resources before submission
        pending.append((stage, indices, after))
        for i in indices:
            jobs[tasks[i]["id"]] = stage
    if any(stage in tracking.STAGES for stage, _, _ in pending):
        tracking.preflight(tracking.mode(args))
    submitted = {}
    for stage, indices, after in pending:
        argv = commands(m, stage, indices, args, sorted(submitted[s] for s in after))
        print(shlex.join(argv), flush=True)
        job = job_id(subprocess.run(argv, check=True, text=True, stdout=subprocess.PIPE).stdout)
        print(stage, job, "indices", compress(indices), flush=True)
        submitted[stage] = job
        write_json(
            Path("hpc/logs") / f"submission-{job}.json",
            dict(manifest=m["manifest"], stage=stage, indices=indices, argv=argv, job=job),
        )
