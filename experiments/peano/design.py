"""Build the scientific graph and pack independent tasks into single-node allocations."""

import re
from importlib import metadata
from pathlib import Path

from rechunk.io import ROOT, code_id, digest, sha256, versions

GPU = {"aiq": "b200", "gpuq": "h200"}
KINDS = ("exact", "standard", "multistep")
GEOMETRIES = ("standard", "pose", "rotation", "replan")
SCHEMA = 1


def software():
    """Fingerprint code that can run in a worker, without importing Torch at submission."""
    paths = [
        *(ROOT / "experiments").rglob("*.py"),
        *(ROOT / "hpc" / "peano").glob("*.*"),
    ]
    deps = versions()
    for package in ("wandb", "pillow", "jax", "jaxlib", "mujoco", "mujoco-mjx"):
        try:
            deps[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            deps[package] = None
    return {
        "core": code_id(),
        "extensions": digest({str(f.relative_to(ROOT)): sha256(f) for f in paths if f.is_file()}),
        "dependencies": deps,
    }


def _unique(values, what):
    if not values or len(set(values)) != len(values):
        raise ValueError(f"Expected nonempty distinct {what}")
    return list(values)


def configuration(a):
    if a.paths_lock is not None:
        from . import paths_confirmation

        return paths_confirmation.configuration(a)
    confirm = a.confirm
    if a.wandb_per_dataset and (a.study != "pendulum" or a.wandb == "disabled"):
        raise ValueError("--wandb-per-dataset requires pendulum with offline or online tracking")
    if (a.maneuver is None) != (a.prediction is None):
        raise ValueError("Specify --maneuver and --prediction together")
    if a.maneuver is not None and (
        a.study != "pushing"
        or a.refit_from
        or a.retry_from
        or a.constrained
        or a.intermediate
        or confirm
    ):
        raise ValueError("Use --maneuver with a new standard pushing study only")
    if a.refit_from is not None:
        from . import pushing_refit

        return pushing_refit.configuration(a)
    if a.retry_from is not None:
        from . import pushing_retry

        return pushing_retry.configuration(a)
    if a.constrained and (a.study != "pushing" or a.intermediate or confirm):
        raise ValueError("--constrained is a separate pushing study at K=4")
    if a.intermediate and a.study != "pushing":
        raise ValueError("--intermediate requires pushing with K=4")
    if confirm and (a.study != "pushing" or a.profile != "full"):
        raise ValueError("--confirm requires pushing --profile full")
    if not confirm and a.shooting_horizon is not None:
        raise ValueError("--shooting-horizon requires --confirm")
    if a.study != "pushing" and (a.kinds or a.horizons or a.geometries):
        raise ValueError("Only pushing takes --kinds, --horizons or --geometries")
    if a.study != "pendulum" and a.data_seed is not None:
        raise ValueError("Only pendulum takes --data-seed")
    if a.study == "pendulum" and a.shards is not None:
        raise ValueError("Pendulum automatically shards by anchor")
    first = 4321 if confirm else 3321
    seeds = _unique(a.seeds or range(first, first + (5 if a.profile == "full" else 1)), "seeds")
    if confirm and set(seeds).intersection(range(3321, 3326)):
        raise ValueError("Confirmation needs new fit seeds")
    if any(not 0 < s < 2**31 for s in seeds):
        raise ValueError("Use positive 31-bit fit seeds")
    cfg = {
        "study": a.study,
        "profile": a.profile,
        "seeds": seeds,
        "wandb": a.wandb,
        "confirm": confirm,
        "project": a.project,
    }
    if a.study == "pendulum":
        if a.wandb_per_dataset:
            cfg["wandb_per_dataset"] = True
        cfg["data_seed"] = a.data_seed if a.data_seed is not None else 3321
        if not 0 < cfg["data_seed"] < 2**31:
            raise ValueError("Use a positive 31-bit data seed")
    else:
        if confirm and (len(a.geometries or []) != 1 or len(a.horizons or []) != 1):
            raise ValueError("Lock exactly one --geometries choice and one --horizons value")
        if confirm:
            cfg["shooting_horizon"] = a.shooting_horizon or a.horizons[0]
        k8 = a.study == "k8"
        if a.intermediate:
            cfg["intermediate"] = True
        if a.constrained:
            from .pushing_bounds import PULSES

            cfg["pulses_mm"] = list(PULSES)
        single = a.intermediate or a.constrained
        default_lengths = [8] if k8 else [16] if single else [8, 16]
        default_metrics = ["standard"] if k8 or single else GEOMETRIES
        shards = 4
        if a.maneuver is not None:
            from . import pushing_paths

            cfg.update(
                maneuver=a.maneuver,
                prediction=a.prediction,
                pulses_mm=list(pushing_paths.PULSES),
                bounded_max_steps=512,
            )
            default_lengths = pushing_paths.LENGTHS[a.prediction]
            default_metrics = ["standard"]
            if a.profile == "full":
                shards = 8
        cfg.update(
            kinds=_unique(a.kinds or (KINDS if k8 or confirm else ["exact"]), "dynamics"),
            horizons=_unique(a.horizons or default_lengths, "horizons"),
            geometries=_unique(a.geometries or default_metrics, "metrics"),
            shards=a.shards if a.shards is not None else shards,
        )
        if not 1 <= cfg["shards"] <= (12 if a.profile == "pilot" else 96):
            raise ValueError("Invalid number of proposal shards")
    return cfg


def graph(config):
    if "paths_lock" in config:
        from . import paths_confirmation

        return paths_confirmation.graph(config)
    if "refit_from" in config:
        from . import pushing_refit

        return pushing_refit.graph(config)
    if "retry_from" in config:
        from . import pushing_retry

        return pushing_retry.graph(config)
    if config["study"] == "pendulum":
        from . import pendulum

        return pendulum.stages(config["profile"], config["seeds"], data_seed=config["data_seed"])
    from . import pushing

    return pushing.graph(config)


def validate(stages):
    """Tasks own disjoint directories. Dependencies must point strictly upstream."""
    seen = {}
    ids = set()
    for stage in stages:
        name = stage["name"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in seen:
            raise ValueError(f"Invalid or duplicate stage {name}")
        if not stage["tasks"] or not set(stage["after"]) <= seen.keys():
            raise ValueError(f"Empty stage or missing predecessors for {name}")
        parents = {t for s in stage["after"] for t in seen[s]}
        current = set()
        for task in stage["tasks"]:
            key = task["id"]
            parts = Path(key).parts
            if (
                not parts
                or str(Path(key)) != key
                or Path(key).is_absolute()
                or any(not re.fullmatch(r"[a-zA-Z0-9_+-][a-zA-Z0-9_.+-]*", p) for p in parts)
                or parts[0] in {"plan.json", "logs", "submissions"}
            ):
                raise ValueError(f"Bad task path {key}")
            if task["stage"] != name or key in ids:
                raise ValueError(f"Inconsistent or duplicate task {key}")
            if not set(task.get("depends", [])) <= parents:
                raise ValueError(f"Missing dependency for {key}")
            ids.add(key)
            current.add(key)
        seen[name] = parents | current
    if not seen or any(str(p) in ids for k in ids for p in Path(k).parents):
        raise ValueError("Empty plan or overlapping task directories")


def build(args):
    cfg = configuration(args)
    stages = graph(cfg)
    validate(stages)
    options = {
        "gpu_partition": args.partition,
        "cpu_partition": args.cpu_partition,
        "cpu_workers": args.cpu_workers,
        "gpu_workers": args.gpu_workers,
        "max_parallel": args.max_parallel,
    }
    plan = {
        "schema": SCHEMA,
        "config": cfg,
        "slurm": options,
        "software": software(),
        "stages": stages,
    }
    return dict(plan, run_id=digest(plan))


def batches(stage, options, done=()):
    """Group once. Resume removes completed tasks without changing their identities."""
    n = options["gpu_workers" if stage["gpu"] else "cpu_workers"]
    pending = [task["id"] for task in stage["tasks"] if task["id"] not in done]
    return [pending[i : i + n] for i in range(0, len(pending), n)]


def resources(stage, options, width):
    gpu = stage["gpu"]
    partition = options["gpu_partition" if gpu else "cpu_partition"]
    if stage.get("mjx"):
        return dict(partition=partition, gres=None, cpus=8, memory=32, time="12:00:00")
    # Independent GPU clients also need CPU for dataloading, evaluation and logging.
    return {
        "partition": partition,
        "gres": f"gpu:{GPU[partition]}:1" if gpu else None,
        "cpus": max(2, 2 * width if gpu else width),
        "memory": max(16, 12 * width if gpu else 4 * width),
        "time": "04:00:00" if gpu else "06:00:00",
    }
