"""One reproducible directory per condition. No training on import or plan."""

import csv
from pathlib import Path

from .. import tracking
from ..artifacts import lock, receipt, transaction
from ..io import code_id, digest, read_json, seed, sha256, versions, write_csv, write_json

PENDULUM = dict(
    data_seed=3321,
    counts=[8, 20, 50, 80, 500],
    noise=[0, 0.1, 0.3, "random"],
    kinds=["ccil", "standard", "multistep"],
    horizons=[1, 2, 4, 8, 16, 32, 64],
    K=4,
    radii=[0.5, 1, 2, 4],
    directions=2,
    anchors=50,
    grid_anchors=50,
    restarts=8,
    lm_steps=50,
    check_models=4,
    wm_updates=800,
)
PUSHING = dict(
    kinds=["standard", "multistep"],
    K=4,
    B=8,
    H=16,
    base_steps=5000,
    post_steps=2500,
    policy_batch=128,
    policy_lr=3e-4,
    policy_width=128,
    policy_blocks=3,
    heun=8,
    train_times=[4, 12, 17, 26, 34, 41],
    draws=16,
    train_pulse=0.025,
    phases={"approach": 6, "contact": 15, "rotation": 33},
    offsets=[-0.08, -0.04, -0.02, 0, 0.02, 0.04, 0.08],
    repeats=8,
    suffix_tol=1e-3,
    data_seed=3321,
)
PILOT = dict(
    pendulum=dict(
        counts=[8],
        noise=[0, 0.3],
        horizons=[1, 8, 32, 64],
        anchors=3,
        grid_anchors=3,
        directions=1,
        radii=[0.5, 2],
        wm_width=128,
        wm_updates=200,
        bc_epochs=50,
        restarts=3,
        lm_steps=15,
        check_models=1,
    ),
    pushing=dict(
        wm_episodes=32,
        val_episodes=8,
        wm_steps=1500,
        base_steps=1500,
        post_steps=750,
        draws=2,
        policy_width=64,
        policy_blocks=2,
        policy_batch=64,
        repeats=3,
        offsets=[-0.04, 0, 0.04],
    ),
)


def add_parser(actions):
    p = actions.add_parser("recovery", help="Pendulum or differentiable planar pushing")
    p.set_defaults(func=execute)
    p.add_argument("task", choices=["pendulum", "pushing"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    p.add_argument("--seed", type=int, default=3321, help="Fit seed (data split is separate)")
    p.add_argument("--config", type=Path, help="JSON overrides to the selected profile")
    p.add_argument(
        "--shooting",
        action="store_true",
        help="Add bounded shooting and the two shared-start policies to planar pushing",
    )
    p.add_argument(
        "--reuse-from",
        type=Path,
        help="With --shooting, import frozen inputs from a completed pushing run into a new output",
    )
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu", help="Training and policy device"
    )
    p.add_argument("--wandb", choices=tracking.MODES)
    p.add_argument(
        "--workers", type=int, default=1, help="CPU processes for Pendulum recovery starts"
    )
    p.add_argument(
        "--resume", action="store_true", help="Verify completed cells and resume partial work"
    )
    p.add_argument(
        "--plan", action="store_true", help="List resolved cells without running or writing"
    )
    p.add_argument(
        "--only", nargs="+", help="One or more cell names from --plan. Includes shared base."
    )
    p.add_argument("--index", type=int, help="Zero-based cell from --plan, useful for arrays")


def resolve(a, module):
    import math

    from ..geometry.options import Options

    defaults = PENDULUM if a.task == "pendulum" else PUSHING
    cfg = {
        **module.DEFAULTS,
        **defaults,
        "validation_windows": 128,
        "solver": dict(
            max_step=0.25,
            rtol=1e-4,
            atol=1e-6,
            max_steps=128,
            max_retries=8,
            endpoint_tol=1e-6,
            direct_maxiter=100,
        ),
    }
    if a.profile == "pilot":
        cfg.update(PILOT[a.task])
    shooting = getattr(a, "shooting", False)
    if getattr(a, "reuse_from", None) and not shooting:
        raise ValueError("--reuse-from requires --shooting")
    if shooting:
        if a.task != "pushing":
            raise ValueError("--shooting extends pushing only. Pendulum already includes shooting.")
        cfg.update(restarts=8, lm_steps=50)
    changes = read_json(a.config) if a.config else {}
    if not isinstance(changes, dict) or changes.keys() - cfg.keys():
        raise ValueError(f"Expected JSON mapping with keys from {sorted(cfg)}")
    if not isinstance(changes.get("solver", {}), dict):
        raise TypeError("solver must be an object")
    if "solver" in changes:
        changes["solver"] = {**cfg["solver"], **changes["solver"]}
    for k, v in changes.items():
        if type(cfg[k]) is int and k != "wm_updates" and type(v) is not int:
            raise ValueError(f"{k} must be an integer")
        if isinstance(cfg[k], list) and not isinstance(v, list):
            raise TypeError(f"{k} must be a list")
    cfg.update(changes)
    Options(**cfg["solver"])
    if a.seed < 0:
        raise ValueError("Negative seed")
    if a.workers < 1 or (a.task != "pendulum" and a.workers != 1):
        raise ValueError(
            "Use a positive number of workers, only Pendulum accepts multiple workers."
        )
    for key, v in cfg.items():
        if isinstance(v, list) and (not v or len(set(v)) != len(v)):
            raise ValueError(f"Empty or repeated {key}")
        if type(v) in (float, int) and (
            not math.isfinite(v) or v < 0 or v == 0 and key not in {"check_models", "data_seed"}
        ):
            raise ValueError(f"Invalid {key}")
    if not set(cfg["kinds"]) <= set(defaults["kinds"]):
        raise ValueError("Unknown dynamics type")
    if a.task == "pendulum":
        if sorted(cfg["horizons"]) != cfg["horizons"] or max(cfg["horizons"]) >= cfg["frames"]:
            raise ValueError("Require strictly increasing horizons shorter than frames")
        if any(type(n) is not int or n <= 0 for n in cfg["horizons"] + cfg["counts"]):
            raise ValueError("Invalid count or horizon")
        if min(cfg["radii"]) <= 0 or cfg["grid_anchors"] > cfg["anchors"]:
            raise ValueError("Use positive radii and grid_anchors <= anchors")
        if not all(math.isfinite(x) for x in cfg["radii"]):
            raise ValueError("Finite radii required")
        if cfg["wm_updates"] is not None and type(cfg["wm_updates"]) is not int:
            raise ValueError("wm_updates must be null or a positive integer")
        if cfg["anchors"] > 8 * (cfg["frames"] - max(cfg["horizons"])):
            raise ValueError("Too many anchors for the eight reference trajectories")
        if "multistep" in cfg["kinds"] and not 2 <= cfg["unroll"] < cfg["frames"]:
            raise ValueError("Invalid training unroll")
        if any(
            s != "random" and (type(s) not in (float, int) or not math.isfinite(s) or s < 0)
            for s in cfg["noise"]
        ):
            raise ValueError("Invalid noise")
    else:
        if not 2 <= cfg["wm_horizon"] <= module.STEPS:
            raise ValueError("Require 2 <= wm_horizon <= 96")
        if not 1 <= cfg["K"] <= cfg["B"] <= cfg["H"]:
            raise ValueError("Require K <= B <= H")
        if not isinstance(cfg["phases"], dict) or "nominal" in cfg["phases"]:
            raise ValueError("Expected named handoff phases, 'nominal' is reserved")
        if not cfg["phases"] or any(
            type(t) is not int or t < 0 or t + cfg["H"] + cfg["K"] > module.STEPS
            for t in [*cfg["train_times"], *cfg["phases"].values()]
        ):
            raise ValueError("Invalid phases or incomplete handoff window")
        if cfg["policy_batch"] % 2 or cfg["policy_width"] % 4:
            raise ValueError("Even batch and width divisible by four required")
        if (
            0 not in cfg["offsets"]
            or len(cfg["offsets"]) < 2
            or not all(math.isfinite(x) for x in cfg["offsets"])
        ):
            raise ValueError("Include zero and a nonzero offset")
    return cfg


def cells(task, cfg):
    yield "exact", dict(kind="exact")
    if task == "pushing":
        for k in cfg["kinds"]:
            yield k, dict(kind=k)
    else:
        for n in cfg["counts"]:
            for sigma in cfg["noise"]:
                tag = (
                    "random" if sigma == "random" else "expert" if sigma == 0 else f"noise-{sigma}"
                )
                for k in cfg["kinds"]:
                    yield f"{k}-n{n}-{tag}", dict(kind=k, count=n, noise=sigma)


def execute(a):
    import os
    from importlib import import_module

    if not a.plan:
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[key] = "1"
    module = import_module(f"rechunk.recovery.{a.task}")
    cfg = resolve(a, module)
    grid = dict(cells(a.task, cfg))
    selected = a.only
    if a.index is not None:
        if a.only or not 0 <= a.index < len(grid):
            raise ValueError("Use --only or one valid --index")
        selected = [list(grid)[a.index]]
    if selected and set(selected) - grid.keys() - {"base"}:
        raise ValueError(f"Unknown cells. Choose from base, {', '.join(grid)}")
    if a.plan and not a.reuse_from:
        return _plan(cfg, grid)
    meta = dict(
        experiment=a.task,
        profile=a.profile,
        cfg=cfg,
        seed=a.seed,
        device=a.device,
        code=code_id(),
        dependencies=versions(),
        cells=grid,
    )
    from importlib.metadata import version

    meta["dependencies"]["pillow"] = version("pillow")
    if cfg.get("historical_starts"):
        meta["historical_sha256"] = sha256(cfg["historical_starts"])
    root = a.out
    if a.reuse_from:
        from .reuse import inspect_source

        meta["reuse"] = inspect_source(a.reuse_from, root, meta)
        print(f"Verified frozen inputs from {a.reuse_from}", flush=True)
        if a.plan:
            return _plan(cfg, grid)
    mode = tracking.mode(a)
    tracking.preflight(mode)
    import torch

    torch.set_num_threads(1)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    with lock(root):
        if (root / "manifest.json").exists():
            if read_json(root / "manifest.json") != meta or not a.resume:
                raise ValueError(
                    "Output exists. Use --resume with identical inputs or choose a fresh directory."
                )
        elif any(not p.name.startswith(".") for p in root.iterdir()):
            raise ValueError("Refusing to overwrite an unrelated directory")
        else:
            write_json(root / "manifest.json", meta)
    meta["group"] = f"{a.task}-{a.profile}-{digest(meta)[:10]}"
    print(f"{meta['group']} · {mode} tracking · {root}", flush=True)
    parent = _stage(root, meta, "base", {}, mode, a.resume, source=a.reuse_from)
    for name in grid:
        if selected and name not in selected:
            continue
        _stage(
            root,
            meta,
            name,
            {"base": parent},
            mode,
            a.resume,
            workers=a.workers,
            source=a.reuse_from,
        )
    collect(root, meta, parent)


def _plan(cfg, grid):
    import json

    print(json.dumps(cfg, indent=2))
    for index, name in enumerate(grid):
        print(index, name)


def _stage(root, meta, name, parents, mode, resume, workers=1, source=None):
    from .gallery import write_gallery
    from .telemetry import session

    out = root / name
    info = {**meta, "cell": name}
    ident = digest([info, parents])
    if (out / "DONE.json").exists():
        rec = receipt(out, ident)
        if rec["parents"] != parents:
            raise ValueError("Stale parent")
        print("Verified", name, flush=True)
        return rec["checksum"]
    with transaction(out, ident, info, parents, resume):
        print(f"Starting {name}", flush=True)
        if source is not None:
            from .reuse import import_inputs

            import_inputs(source, meta["reuse"], name, out)
        with session(mode, meta["experiment"], out, meta["group"], name, info) as logger:
            if name == "base":
                base(meta, out, logger)
            else:
                work(meta, name, out, logger, workers)
            write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))
    return receipt(out, ident)["checksum"]


def _save_data(out, data):
    import numpy as np

    from ..io import atomic

    with atomic(out / "data.npz") as tmp:
        np.savez_compressed(tmp, **data)


def base(meta, out, logger):
    from . import pendulum, pushing

    cfg = meta["cfg"]
    if meta["experiment"] == "pendulum":
        data = pendulum.data(cfg, 8, 0, cfg["data_seed"])
        _save_data(out, data)
        bc = pendulum.fit(
            cfg, data, "bc", meta["seed"], meta["device"], out, logger.callback("base")
        )
        import numpy as np

        x = data["val_x"][0, 0]
        path = [x]
        for _ in range(len(data["val_u"][0])):
            path.append(pendulum.exact_step(path[-1], bc(path[-1])))
        logger.movie(
            "held-out-swing", dict(Expert=data["val_x"][0], BC=np.asarray(path)), dt=pendulum.DT
        )
    else:
        from .students import load, pretrain, preview

        if "reuse" in meta:
            import numpy as np

            ck, net = load(cfg, out / "policy.pt", meta["device"])
            if ck["step"] != cfg["base_steps"]:
                raise ValueError("Incomplete frozen base checkpoint")
            with np.load(out / "data.npz", allow_pickle=False) as data:
                preview(cfg, dict(data), net, meta["seed"], logger)
            logger.metrics("reuse", dict(base_step=ck["step"]))
            return

        data = pushing.data(cfg, cfg["data_seed"])
        _save_data(out, data)
        pretrain(cfg, data, meta["seed"], meta["device"], out, logger)


def work(meta, name, out, logger, workers):
    import numpy as np

    from . import pendulum, pushing, swing
    from .diagnostics import validation
    from .transport import dynamics

    base_dir = out.parent / "base"
    with np.load(base_dir / "data.npz", allow_pickle=False) as archive:
        data = dict(archive)
    task = meta["experiment"]
    cfg = meta["cfg"]
    cell = meta["cells"][name]
    seed0 = meta["seed"]
    module = pendulum if task == "pendulum" else pushing
    truth = dynamics(module)
    model = truth
    checks = []
    if task == "pendulum":
        primary = name in ("exact", "ccil-n8-expert")
        cfg = dict(
            cfg,
            draw_anchors=cfg["anchors"],
            anchors=cfg["anchors"] if primary else cfg["grid_anchors"],
        )
    write_json(out / "condition.json", dict(cell=cell, resolved=cfg))
    if name != "exact":
        if task == "pendulum":
            train = pendulum.data(cfg, cell["count"], cell["noise"], cfg["data_seed"])
            if not all(np.array_equal(train[k], data[k]) for k in ("val_x", "val_u")):
                raise ValueError("Validation changed across cells")
            _save_data(out, train)
        else:
            train = data
        if "reuse" in meta:
            wm = module.load(cfg, cell["kind"], out)
            logger.metrics(
                "reuse", dict(wm_step=read_json(out / "validation.json")["best"]["step"])
            )
        else:
            wm = module.fit(
                cfg, train, cell["kind"], seed0, meta["device"], out, logger.callback("wm")
            )
        model = dynamics(module, wm)
        horizons = (
            cfg["horizons"]
            if task == "pendulum"
            else [cfg["K"], cfg["B"], cfg["K"] + cfg["B"], cfg["H"]]
        )
        validation(
            task,
            data,
            model,
            truth,
            horizons,
            cfg["validation_windows"],
            cfg.get("data_seed", seed0),
            out,
            logger,
        )
        if task == "pendulum" and primary:
            for j in range(1, cfg["check_models"] + 1):
                rng = np.random.default_rng([171, 3, j, seed0])
                choice = rng.integers(0, len(data["x"]), size=len(data["x"]))
                sample = {k: (v if k.startswith("val_") else v[choice]) for k, v in train.items()}
                dest = out / f"bootstrap-{j}"
                check = pendulum.fit(
                    cfg,
                    sample,
                    "ccil",
                    seed("member", j, seed0),
                    meta["device"],
                    dest,
                    logger.callback(f"bootstrap-{j}"),
                )
                write_json(dest / "episode_ids.json", sample["train_ids"])
                checks.append(dynamics(pendulum, check))
    if task == "pendulum":
        bc = pendulum.load(cfg, "bc", base_dir)
        swing.run(cfg, data, model, checks, bc, out, logger, workers)
    else:
        from .students import run

        run(cfg, data, model, seed0, meta["device"], out, logger)


def collect(root, meta, base_hash):
    from .gallery import write_gallery

    with lock(root):
        parents = {"base": base_hash}
        receipts = {}
        for name in meta["cells"]:
            if (root / name / "DONE.json").exists():
                ident = digest([{**meta, "cell": name}, parents])
                rec = receipt(root / name, ident, mode="quick")
                if rec["parents"] != parents:
                    raise ValueError("Stale parent")
                receipts[name] = rec
        for table in (
            "summary",
            "matched",
            "coverage",
            "validation",
            "policy",
            "teacher-comparison",
            "policy-comparison",
        ):
            rows = []
            for name in meta["cells"]:
                parent = root / name
                path = parent / f"{table}.csv"
                if name in receipts and path.name in receipts[name]["files"]:
                    if sha256(path) != receipts[name]["files"][path.name]:
                        raise ValueError(f"Corrupt summary {path}")
                    with path.open() as f:
                        rows.extend(dict(cell=name, **row) for row in csv.DictReader(f))
            if rows:
                write_csv(root / f"{table}.csv", rows)
        write_json(
            root / "progress.json",
            dict(
                completed=list(receipts),
                pending=[name for name in meta["cells"] if name not in receipts],
            ),
        )
        archives = [
            path
            for name in ("base", *receipts)
            for path in sorted((root / name / "motion").glob("*.npz"))
        ]
        write_gallery(root, root / "motion.html", archives)
    print("Saved", root, flush=True)
    print("Watch", (root / "motion.html").resolve().as_uri(), flush=True)
