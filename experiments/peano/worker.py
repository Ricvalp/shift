"""One srun task per allocation, one isolated process per concurrently running method."""

import os
from multiprocessing import get_context

from rechunk.io import digest, read_json

from . import state


def _configure(config):
    if config["project"]:
        os.environ["WANDB_PROJECT"] = config["project"]
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if config["device"] == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one Slurm-assigned GPU")
        torch.cuda.set_device(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        os.environ["SHIFT_GPU_MODEL"] = torch.cuda.get_device_name(0)
        print(f"PID {os.getpid()} using {os.environ['SHIFT_GPU_MODEL']}", flush=True)


def _one(root, config, task, parents):
    _configure(config)
    if config["study"] == "panda":
        from experiments.panda.study import run
    elif "paths_lock" in config:
        from .paths_confirmation import run
    elif "refit_from" in config:
        from .pushing_refit import run
    elif "retry_from" in config:
        from .pushing_retry import run
    elif config["study"] == "pendulum":
        from .pendulum import run
    elif "maneuver" in config and task["stage"] == "reference":
        from .pushing_paths import reference as run
    elif "maneuver" in config and task["stage"] == "report":
        from .pushing_paths_report import run
    elif task["stage"] == "report":
        from .pushing_report import run
    else:
        from .pushing import run
    state.execute(root, config, task, parents, run)


def parallel(target, items):
    """Run each item in a fresh process, including independent CUDA and RNG state."""
    ctx = get_context("spawn")
    children = {}
    try:
        for key, args in items:
            p = ctx.Process(target=target, args=args, name=key)
            p.start()
            children[key] = p
    finally:
        for p in children.values():
            p.join()
    errors = {key: p.exitcode for key, p in children.items() if p.exitcode}
    if errors:
        raise RuntimeError(f"Failed tasks and exit codes: {errors}")


def bundle(root, filename, checksum, index):
    if not os.getenv("SLURM_JOB_ID"):
        raise ValueError("Workers require a compute allocation")
    selection = read_json(filename)
    if digest(selection) != checksum or not 0 <= index < len(selection["packs"]):
        raise ValueError("Changed submission or invalid array index")
    plan = state.load(root, selection["run_id"], check_source=True)
    stage = next(s for s in plan["stages"] if s["name"] == selection["stage"])
    items = {t["id"]: t for t in stage["tasks"]}
    keys = selection["packs"][index]
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= items.keys():
        raise ValueError("Invalid bundle")
    if len(keys) > int(os.environ["SLURM_CPUS_PER_TASK"]):
        raise ValueError("Insufficient CPUs")
    config = dict(plan["config"], run_id=plan["run_id"], device="cuda" if stage["gpu"] else "cpu")
    if not stage["gpu"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if config["wandb"] != "disabled":
        from rechunk.tracking import preflight

        preflight(config["wandb"])
    deps = state.dependencies(plan)
    # Verify a shared parent once, before spawning the independent clients.
    parents = {p for key in keys for p in deps[key]}
    known = state.verify(root, plan, keys=parents, require_all=True)
    completed = state.verify(root, plan, keys=[k for k in keys if state.marker(root, k).is_file()])
    pending = [
        (root, config, items[k], {p: known[p] for p in deps[k]}) for k in keys if k not in completed
    ]
    if not pending:
        return
    if len(pending) == 1:
        return _one(*pending[0])
    parallel(_one, [(args[2]["id"], args) for args in pending])
