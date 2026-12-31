"""One independently resumable run per world model, sharing immutable 1A inputs."""

import json
import shutil
from pathlib import Path

from rechunk import tracking
from rechunk.artifacts import lock, receipt, transaction
from rechunk.io import atomic, digest, read_json, sha256, write_json

from .report import METHODS
from .source import CCIL, baseline_rows, frozen_controls, source_inputs


def _model(meta, kind, data, out, logger):
    from rechunk.recovery import pendulum as plant
    from rechunk.recovery.pendulum_learning import _experiment_id
    from rechunk.recovery.transport import dynamics

    cfg, seed = meta["cfg"], meta["seed"]
    path = out / "model.pt"
    if kind == "ccil":
        source = Path(meta["source"]["path"]) / CCIL
        for filename in ("model.pt", "fit.json"):
            with atomic(out / filename) as tmp:
                shutil.copyfile(source / filename, tmp)
        if sha256(path) != meta["source"]["ccil"]:
            raise ValueError("Frozen CCIL checkpoint changed")
        logger.metrics("reuse", dict(wm_updates=cfg["wm_updates"]))
    elif not (out / "frozen.json").exists():
        plant.fit(cfg, data, kind, seed, "cpu", out, logger.callback("wm"))
    elif sha256(path) != read_json(out / "frozen.json")["model"]:
        raise ValueError("Refusing to resume with a different world model")
    fit = read_json(out / "fit.json")
    if (
        fit["identity"] != _experiment_id(cfg, kind, seed, data)
        or fit["final"]["updates"] != cfg["wm_updates"]
        or fit["kind"] != kind
    ):
        raise ValueError(f"{kind} fit does not match the archived inputs and budget")
    return dynamics(plant, plant.load(cfg, kind, out))


def _work(meta, bank, data, out, workers, logger):
    from rechunk.recovery import pendulum as plant
    from rechunk.recovery.diagnostics import validation
    from rechunk.recovery.transport import dynamics

    from .evaluate import generate
    from .outputs import save_cell

    cfg = meta["cfg"]
    kind = meta["cells"][meta["cell"]]["kind"]
    source = Path(meta["source"]["path"])
    cached = kind == "ccil"
    if sha256(source / "base/model.pt") != meta["source"]["bc"]:
        raise ValueError("Frozen BC checkpoint changed")
    bc = plant.load(cfg, "bc", source / "base")
    model = _model(meta, kind, data, out, logger)
    write_json(out / "bank.json", bank)
    validation(
        "pendulum",
        data,
        model,
        dynamics(plant),
        cfg["horizons"],
        cfg["validation_windows"],
        cfg["data_seed"],
        out,
        logger,
    )
    rows = generate(out, workers, bank, data, model, bc, cfg, cached, logger)
    if cached:
        rows.extend(
            baseline_rows(
                source / CCIL / "candidates.jsonl",
                len(bank["starts"]),
                meta["source"]["candidates"],
            )
        )
    controls = frozen_controls(source / CCIL / "attempts.csv", meta["source"]["attempts"])
    save_cell(out, rows, bank, data, model, cfg, logger, controls)


def _plan(meta, selected):
    cfg = meta["cfg"]
    n = meta["comparison"]["starts"]
    pairs = n * len(cfg["horizons"])
    return dict(
        group=meta["group"],
        source=meta["source"]["group"],
        models=selected,
        fits=[k for k in selected if k != "ccil"],
        updates_per_fit=cfg["wm_updates"],
        starts=n,
        horizons=cfg["horizons"],
        methods=METHODS,
        constrained_solves=pairs * len(selected),
        baseline_attempts_per_model=pairs * (cfg["restarts"] + len(METHODS) - 2),
        reused_baselines=["ccil"] if "ccil" in selected else [],
        design=meta["comparison"],
    )


def _verify(out, ident, parents):
    done = receipt(out, ident)
    if done["parents"] != parents:
        raise ValueError(f"Stale inputs for {out}")
    return done["checksum"]


def run(args):
    meta, bank, data = source_inputs(args.source, args.profile)
    selected = args.only or meta["cfg"]["kinds"]
    print(json.dumps(_plan(meta, selected), indent=2), flush=True)
    if args.plan:
        return

    import torch

    from rechunk.recovery.telemetry import session
    from .outputs import collect

    torch.set_num_threads(1)
    tracking.preflight(args.wandb)
    root = args.out
    parents = meta["source"]["parents"]
    with lock(root):
        manifest = root / "manifest.json"
        if manifest.exists():
            if not args.resume or read_json(manifest) != meta:
                raise ValueError("Use --resume with identical inputs or choose a fresh --out")
        elif any(not p.name.startswith(".") for p in root.iterdir()):
            raise ValueError(f"Refusing to overwrite {root}")
        else:
            write_json(manifest, meta)
        completed = {}
        for name in meta["cells"]:
            out = root / name
            if (out / "DONE.json").exists():
                ident = digest([dict(meta, cell=name), parents])
                completed[name] = _verify(out, ident, parents)
                print(f"Verified {name}", flush=True)
        if completed:
            collect(root, meta, completed)
        for name, cell in meta["cells"].items():
            if name in completed or cell["kind"] not in selected:
                continue
            print(f"Starting {name}", flush=True)
            out = root / name
            info = dict(meta, cell=name)
            ident = digest([info, parents])
            with transaction(out, ident, info, parents, args.resume):
                with session(args.wandb, "pendulum", out, meta["group"], name, info) as logger:
                    _work(info, bank, data, out, args.workers, logger)
            completed[name] = _verify(out, ident, parents)
            collect(root, meta, completed)
        print(f"Read {root / 'report.md'}", flush=True)
