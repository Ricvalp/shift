"""Plan, run locally or submit the single-demonstration Panda study."""

import argparse
import os
from pathlib import Path

from experiments.peano import design, slurm, state
from rechunk.artifacts import lock
from rechunk.io import ROOT, digest, read_json, sha256, write_json

from .study_protocol import FAMILIES, POLICIES, TRAIN

DATA = ROOT / "experiments" / "panda" / "data"
STOPS = ("audit", "collection", "report")


def inputs():
    return {f: sha256(DATA / f) for f in ("scene.zip", "panda.npz")}


def configuration(profile, wandb, video):
    from .study_teacher import defaults

    smoke, full = profile == "smoke", profile == "full"
    teacher = defaults()
    times = TRAIN
    if smoke:
        # A software fixture only. Include a small known joint perturbation
        # alongside real policy samples to exercise nonempty training pools.
        times = {"approach": [40]}
        teacher.update(lm_steps=3, restarts=1, bounded_max_steps=4)
        teacher["solver"].update(max_steps=8, direct_maxiter=4, max_retries=2)
    return dict(
        study="panda",
        profile=profile,
        wandb=wandb,
        project=os.getenv("WANDB_PROJECT") or "shift",
        inputs=inputs(),
        episode=0,
        teacher=teacher,
        video=video,
        seeds=list(range(4321, 4326)) if full else [4320],
        policies=POLICIES,
        train_times=times,
        radius_mm=12,
        train_draws=6 if full else (1 if smoke else 2),
        shards=12 if full else (1 if smoke else 4),
        grid_mm=[-12, -6, 0, 6, 12] if full else ([0] if smoke else [-8, 0, 8]),
        eval_draws=8 if full else (1 if smoke else 2),
        base_steps=4000 if full else (3 if smoke else 1000),
        post_steps=2000 if full else (2 if smoke else 500),
    )


def graph(cfg):
    stages = []

    def add(name, gpu, tasks, **options):
        after = [stages[-1]["name"]] if stages else []
        stages.append(
            dict(
                name=name,
                gpu=gpu,
                after=after,
                tasks=[dict(stage=name, **t) for t in tasks],
                **options,
            )
        )

    fits = cfg["seeds"]
    add("audit", False, [dict(id="audit")], mjx=True)
    add("base", True, [dict(id=f"base/s{s}", fit=s) for s in fits])
    add(
        "teacher",
        False,
        [
            dict(
                id=f"teacher/s{s}/{family}/{i}",
                fit=s,
                family=family,
                shard=i,
                depends=[f"base/s{s}"],
            )
            for s in fits
            for family in FAMILIES
            for i in range(cfg["shards"])
        ],
        mjx=True,
    )
    add("collection", False, [dict(id="collection")])
    add(
        "student",
        True,
        [
            dict(id=f"student/s{s}/{p}", fit=s, policy=p, depends=[f"base/s{s}", "collection"])
            for s in fits
            for p in cfg["policies"]
        ],
    )
    add("report", False, [dict(id="report")])
    design.validate(stages)
    return stages


def build(args):
    cfg = configuration(args.profile, args.wandb, not args.no_video)
    if args.max_parallel < 1 or args.gpu_workers not in range(1, 9):
        raise ValueError("Choose positive concurrency and 1 to 8 processes per GPU")
    if args.profile == "smoke" and args.wandb != "disabled":
        raise ValueError("Keep the local software fixture out of W&B")
    plan = dict(
        schema=design.SCHEMA,
        config=cfg,
        stages=graph(cfg),
        slurm=dict(
            cpu_partition="gpuq",
            gpu_partition=args.partition,
            cpu_workers=1,
            gpu_workers=args.gpu_workers,
            max_parallel=args.max_parallel,
        ),
        software=design.software(),
    )
    return dict(plan, run_id=digest(plan))


def require_audit(root):
    if not read_json(root / "audit/audit.json")["passed"]:
        raise ValueError(
            "The Panda replay/derivative gate failed. Inspect audit/audit.json before proceeding."
        )


def run(root, config, task):
    """Called by the Peano worker or sequentially by the local runner."""
    from rechunk.recovery.telemetry import session

    if "fixed_source" in config:
        from .fixed_jobs import dispatch

        # Keep the absolute location of the parent run local to the cluster.
        source = {k: v for k, v in config["fixed_source"].items() if k != "root"}
        tracking_config = dict(config, fixed_source=source)
    else:
        from .study_jobs import dispatch

        tracking_config = config
        if task["stage"] != "audit":
            require_audit(root)
    if inputs() != config["inputs"]:
        raise ValueError("Panda archive changed since planning")
    out = root / task["id"]
    name = task["id"].replace("/", "-")
    group = f"panda-{config['profile']}-{config['run_id'][:12]}"
    tags = dict(
        cfg=tracking_config,
        cells={},
        profile=config["profile"],
        seed=task.get("fit", 0),
        run_name=f"{group}-{name}",
    )
    with session(config["wandb"], "panda", out, group, name, tags) as log:
        dispatch(root, config, task, out, log)


def local(root, plan, through, *, fixed_gripper=False):
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if plan is not None:
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / "plan.json", plan)
    with lock(root):
        plan = state.load(root, check_source=True)
        if ("fixed_source" in plan["config"]) != fixed_gripper:
            raise ValueError("Use the original Panda launcher for this output directory")
        if (
            plan["config"]["study"] != "panda"
            or slurm.history(root)
            or (root / "submissions").exists()
        ):
            raise ValueError("Expected a local Panda study. Use resume for a Slurm run.")
        cfg = dict(plan["config"], run_id=plan["run_id"], device="cpu")
        os.environ["WANDB_PROJECT"] = cfg["project"]
        graph_inputs = state.dependencies(plan)
        known = state.verify(root, plan)
        for stage in plan["stages"]:
            for task in stage["tasks"]:
                key = task["id"]
                if key not in known:
                    parents = {p: known[p] for p in graph_inputs[key]}
                    state.execute(root, cfg, task, parents, run)
                    known[key] = read_json(state.marker(root, key))["checksum"]
            if stage["name"] == through:
                break
        state.verify(root, plan)
        if not fixed_gripper:
            require_audit(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "run", "submit", "resume", "status"):
        p = sub.add_parser(action)
        if action != "plan":
            p.add_argument("--out", type=Path, required=True)
        if action in ("plan", "run", "submit"):
            p.add_argument("--profile", choices=["smoke", "pilot", "full"], default="pilot")
            p.add_argument("--wandb", choices=["disabled", "offline", "online"], default="disabled")
            p.add_argument("--no-video", action="store_true")
            p.add_argument("--max-parallel", type=int, default=12)
            p.add_argument("--gpu-workers", type=int, default=4)
            p.add_argument("--partition", choices=list(design.GPU), default="gpuq")
        if action in ("submit", "run", "resume"):
            p.add_argument(
                "--through",
                choices=STOPS,
                default="audit",
                help="Stop after this stage (default audit)",
            )
        if action == "run":
            p.add_argument("--resume", action="store_true", help="Use settings from the saved plan")
        if action == "status":
            p.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "plan":
        return slurm.describe(build(args))
    root = args.out.resolve()
    if args.action == "status":
        return slurm.status(root, args.verify)
    os.environ["JAX_PLATFORMS"] = "cpu"
    if args.action == "run":
        return local(root, None if args.resume else build(args), args.through)
    if args.action == "submit":
        plan = build(args)
        if args.profile == "smoke" or args.through != "audit":
            parser.error("Submit pilot/full through audit first. Use resume to advance.")
    else:
        plan = state.load(root, check_source=True)
        if (
            plan["config"]["study"] != "panda"
            or "fixed_source" in plan["config"]
            or not (root / "logs").is_dir()
            or plan["config"]["profile"] == "smoke"
        ):
            parser.error("Expected a Panda Slurm plan")
        if args.through != "audit":
            if not state.marker(root, "audit").exists():
                parser.error("Wait for the audit to finish or resume through audit")
            require_audit(root)
        if args.through == "report" and not state.marker(root, "collection").exists():
            parser.error("Review the collection stage first")
        plan = None
    slurm.submit(root, plan, through=args.through)


if __name__ == "__main__":
    main()
