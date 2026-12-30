"""Frozen experimental design. Only pure plans and file fingerprints live here."""

from importlib import metadata
from pathlib import Path

from rechunk.io import code_id, digest, sha256, versions

EXPERIMENT = "pendulum-students"
BLOCKS = (64, 16)
ARMS = ("duplicate", "copied", "shooting", "direct", "lift", "constrained")
POOLS = ("natural", "matched")
BUDGETS = (200, 800, 3200)
COUNTS = (2, 4, 8)
STAGES = ("diagnose", "single", "chunk", "report", "inspect", "publish")
SEEDS = (3321, 3322, 3323, 3324, 3325)


def settings(profile, diagnostic):
    full = profile == "full"
    split = "diagnostic" if diagnostic else "test" if full else "pilot"
    return {
        "experiment": EXPERIMENT,
        "schema": 1,
        "profile": profile,
        "split": split,
        "episodes": (64 if full else 24) if diagnostic else (100 if full else 12),
        "eval_seed": 73219,
        "seeds": list(SEEDS[: (3 if diagnostic else 5) if full else 1]),
        "counts": list(COUNTS) if diagnostic else [8],
        "budgets": list(BUDGETS) if diagnostic else [800],
        "post_updates": 0 if diagnostic else 400,
        "blocks": [] if diagnostic else list(BLOCKS),
        "batch": 512,
        "width": 128,
        "lr": 0.001,
        "added_fraction": 0.5,
        "device": "cpu",
        "resource": "CPU, float32 supervised learning, float64 closed-loop evaluation",
        "cell": "d3c3s3",
        "torque": 3,
    }


def software():
    deps = versions()
    for package in ("wandb", "pillow"):
        try:
            deps[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            deps[package] = None
    package = Path(__file__).parent
    files = [
        f
        for d in (package, package.parent / "boundary")
        for f in d.iterdir()
        if f.suffix in (".py", ".md")
    ]
    return {
        "legacy": code_id(),
        "extension": digest({str(f.relative_to(package.parent)): sha256(f) for f in files}),
        "versions": deps,
    }


def build(args):
    """Deduplicate fits and policy evaluations across correction blocks and K."""
    diagnostic = "diagnose" in args.stages
    cfg = settings(args.profile, diagnostic)
    tasks = {}

    def add(task):
        name = task["name"]
        if tasks.setdefault(name, task) != task:
            raise ValueError(f"Inconsistent specification of {name}")
        return name

    def fit(run, H, n, seed, *, arm="base", pool="control", B=0, parent=None):
        task = {
            "name": f"fit/{run}",
            "stage": "fit",
            "H": H,
            "count": n,
            "seed": seed,
            "arm": arm,
            "pool": pool,
            "B": B,
            "updates": cfg["budgets"][-1] if parent is None else cfg["post_updates"],
            "snapshots": cfg["budgets"][:-1] if diagnostic else [],
            "parent": parent,
            "depends": ["data"] + ([parent] if parent else []),
        }
        return add(task)

    def evaluate(model, K, intermediate=None):
        if model == "data":
            spec = {
                "H": 1,
                "seed": 3321,
                "count": 8,
                "B": 0,
                "arm": "historical",
                "pool": "control",
                "updates": 800,
            }
            title = "historical"
        else:
            spec = {
                k: tasks[model][k] for k in ("H", "seed", "count", "B", "arm", "pool", "updates")
            }
            title = model.removeprefix("fit/")
        if intermediate is not None:
            if intermediate not in tasks[model]["snapshots"]:
                raise ValueError("Unscheduled snapshot")
            spec["updates"] = intermediate
            title += f"-u{intermediate}"
        add(
            dict(
                name=f"eval/{title}-k{K}",
                stage="eval",
                model=model,
                intermediate=intermediate,
                depends=["bank", model],
                K=K,
                **spec,
            )
        )

    seeds = sorted(args.seeds or cfg["seeds"])
    if diagnostic:
        evaluate("data", 1)
        if not args.baseline_only:
            for s in seeds:
                for n in cfg["counts"]:
                    parent = fit(f"diagnostic-n{n}-s{s}", 1, n, s)
                    for u in cfg["budgets"][:-1]:
                        evaluate(parent, 1, u)
                    evaluate(parent, 1)
    else:
        for study in ("single", "chunk"):
            if study not in args.stages:
                continue
            for B in args.blocks:
                H = 1 if study == "single" else B
                prefixes = (1,) if H == 1 else args.prefixes
                for s in seeds:
                    run = f"h{H}-s{s}"
                    base = fit(f"{run}-base", H, 8, s)
                    cont = fit(f"{run}-continued", H, 8, s, arm="continued", parent=base)
                    for k in prefixes:
                        evaluate(base, k)
                        evaluate(cont, k)
                    for pool in args.pools:
                        for arm in args.arms:
                            model = fit(
                                f"{run}-b{B}-{pool}-{arm}",
                                H,
                                8,
                                s,
                                arm=arm,
                                pool=pool,
                                B=B,
                                parent=base,
                            )
                            for k in prefixes:
                                evaluate(model, k)
    return cfg, tasks


def preview(args):
    cfg, tasks = build(args)
    fits = [t for t in tasks.values() if t["stage"] == "fit"]
    evaluations = len(tasks) - len(fits)
    return {
        "settings": cfg,
        "source": str(args.source),
        "out": str(args.out) if args.out else None,
        "pretraining": sum(t["parent"] is None for t in fits),
        "post_training": sum(t["parent"] is not None for t in fits),
        "updates": sum(t["updates"] for t in fits),
        "evaluations": evaluations,
        "evaluate_cases": evaluations
        * (cfg["episodes"] * 11 + (435 if cfg["split"] == "diagnostic" else 0)),
        "cases_are_upper_bound": cfg["split"] == "diagnostic",
        "fits": [t["name"] for t in fits],
        "evaluation_ids": [t["name"] for t in tasks.values() if t["stage"] == "eval"],
        "workers": args.workers,
        "tracking": args.wandb,
        "report": "report" in args.stages,
        "note": "Standalone totals before reuse. Diagnostic counts allow up to 400 archived starts with a full final hold interval. No source data or checkpoints opened. No tasks started.",
    }
