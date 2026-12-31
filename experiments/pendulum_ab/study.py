"""Resumable CPU-only work graph. Only the B2 fit cells update weights."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from rechunk import tracking
from rechunk.artifacts import Journal, lock, receipt, transaction
from rechunk.io import digest, read_json, sha256, write_json

from . import design, report


def _plan(meta, selected):
    cfg = meta["cfg"]
    n = meta["comparison"]["starts"]
    counts = {}
    for name in selected:
        cell = meta["cells"][name]
        if not cell["analysis"]:
            counts[name] = (
                len(design.TARGETS)
                * n
                * len(cfg["horizons"])
                * sum(cfg["restarts"] if m == "shooting" else 1 for m in design.methods(cell))
            )
    return dict(
        group=meta["group"],
        ordered_cells=selected,
        fits=[n for n in selected if n.startswith("fit-")],
        updates_per_fit=cfg["wm_updates"],
        seed=meta["seed"],
        horizons=cfg["horizons"],
        methods=list(design.METHODS),
        b3_addition="tube",
        design=meta["comparison"],
        solver_candidates_including_restarts=counts,
    )


def _model(meta, data, root, logger):
    from rechunk.recovery import pendulum as plant
    from rechunk.recovery.transport import dynamics

    cell = meta["cells"][meta["cell"]]
    kind, act = cell["kind"], cell["activation"]
    cfg = meta["cfg"]
    if act == "relu":
        source = meta["models"][kind]
        path = Path(source["path"])
        if sha256(path / "model.pt") != source["model"]:
            raise ValueError(f"Frozen {kind} checkpoint changed")
        model = dynamics(plant, plant.load(cfg, kind, path))
    else:
        from . import activations

        path = root / f"fit-{act}"
        args = (cfg, data, kind, meta["seed"], act, path)
        model = activations.fit(*args, logger) if cell["analysis"] else activations.load(*args)
    return model, sha256(path / "model.pt")


def _initialize(context):
    import torch

    global _context
    torch.set_num_threads(1)
    _context = context


def _evaluate(start, context=None):
    cell, bank, data, model, cfg, corrections = context or _context
    if cell["analysis"]:
        from .diagnostics import diagnose

        return diagnose(start, data, model, bank, corrections)
    from .evaluate import evaluate

    return evaluate(start, bank, data, model, cfg, design.methods(cell))


def _pending(pending, workers, context):
    if workers == 1 or len(pending) < 2:
        for start in pending:
            yield _evaluate(start, context)
        return
    with ProcessPoolExecutor(
        max_workers=min(workers, len(pending)),
        mp_context=get_context("spawn"),
        initializer=_initialize,
        initargs=(context,),
    ) as pool:
        yield from pool.map(_evaluate, pending, chunksize=1)


def generate(out, workers, context, model_hash, logger):
    cell, bank, *_ = context
    marker = out / "frozen.json"
    journal = out / "starts.jsonl"
    binding = dict(model=model_hash, bank=digest(bank))
    if marker.exists():
        if read_json(marker) != binding:
            raise ValueError("Frozen weights or perturbations changed")
    elif journal.exists():
        raise ValueError("Missing checkpoint binding")
    else:
        write_json(marker, binding)
    log = Journal(journal)
    starts = bank["starts"]
    if log.rows.keys() - {str(s["start"]) for s in starts}:
        raise ValueError("Unknown start ID in journal")
    pending = [s for s in starts if str(s["start"]) not in log.rows]
    results = _pending(pending, workers, context)
    for start in pending:
        row = log.get(str(start["start"]), partial(next, results))
        metrics = dict(starts=len(log.rows))
        if not cell["analysis"]:
            for r in row:
                if r["horizon"] == design.PRIMARY:
                    prefix = f"{r['target']}_{r['method']}"
                    metrics[prefix + "_accepted"] = int(r["accepted"])
                    metrics[prefix + "_verified"] = int(bool(r["valid"]))
        logger.metrics("progress", metrics)
        if len(log.rows) in (1, len(starts)) or len(log.rows) % 10 == 0:
            print(f"  {len(log.rows)}/{len(starts)} starts", flush=True)
    if next(results, None) is not None:
        raise ValueError("Extra solver result")
    records = [log.rows[str(s["start"])] for s in starts]
    for s, record in zip(starts, records, strict=True):
        if not record or any(
            r["start"] != s["start"] for r in ([record] if cell["analysis"] else record)
        ):
            raise ValueError("Wrong result for journal entry")
    return records


def _work(info, bank, data, corrections, out, workers, logger):
    cell = info["cells"][info["cell"]]
    cfg = info["cfg"]
    model, model_hash = _model(info, data, out.parent, logger)
    write_json(out / "bank.json", bank)
    if cell["analysis"]:
        from rechunk.recovery import pendulum as plant
        from rechunk.recovery.diagnostics import validation
        from rechunk.recovery.transport import dynamics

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
    # Solver workers never receive the exact corrective labels.
    context = (cell, bank, data, model, cfg, corrections if cell["analysis"] else None)
    records = generate(out, workers, context, model_hash, logger)
    if cell["analysis"]:
        from . import diagnostics

        summary = diagnostics.save(records, out, logger, bank, data, model, corrections)
    else:
        rows = [r for record in records for r in record]
        summary = report.save(rows, out, logger, bank, data, model, info)
    write_json(out / "summary.json", summary)


def _init(root, meta, resume):
    path = root / "manifest.json"
    if path.exists():
        if not resume or read_json(path) != meta:
            raise ValueError("Use --resume with identical inputs or choose a fresh --out")
    elif any(not p.name.startswith(".") for p in root.iterdir()):
        raise ValueError(f"Refusing to overwrite {root}")
    else:
        write_json(path, meta)


def _parents(meta, cell, completed):
    parents = {k: completed[k] for k in cell["needs"]}
    if cell["activation"] == "relu":
        parents["checkpoint"] = meta["models"][cell["kind"]]["receipt"]
    parents["archive"] = meta["learned_manifest"]
    if cell["analysis"]:
        parents["exact"] = meta["boundary"]["receipts"]
    return parents


def _verify(out, ident, parents):
    done = receipt(out, ident)
    if (
        done["parents"] != parents
        or not {"summary.json", "starts.jsonl", "frozen.json"} <= done["files"].keys()
    ):
        raise ValueError(f"Missing files or changed parents for {out}")
    return done["checksum"]


def run(args):
    meta, bank, data, corrections = design.inputs(args)
    selected = design.requested(meta["cells"], args.stages)
    print(json.dumps(_plan(meta, selected), indent=2), flush=True)
    if args.plan:
        return

    import torch
    from rechunk.recovery.telemetry import session

    torch.set_num_threads(1)
    tracking.preflight(args.wandb)
    root = args.out
    completed = {}
    with lock(root):
        _init(root, meta, args.resume)
        for name, cell in meta["cells"].items():
            out = root / name
            if (out / "DONE.json").exists():
                parents = _parents(meta, cell, completed)
                ident = digest([dict(meta, cell=name), parents])
                completed[name] = _verify(out, ident, parents)
                print(f"Verified {name}", flush=True)
        if completed:
            report.collect(root, meta, completed)
        for name in selected:
            if name in completed:
                continue
            print(f"Starting {name}", flush=True)
            out = root / name
            info = dict(meta, cell=name)
            parents = _parents(meta, meta["cells"][name], completed)
            ident = digest([info, parents])
            with transaction(out, ident, info, parents, args.resume):
                with session(args.wandb, "pendulum", out, meta["group"], name, info) as logger:
                    _work(info, bank, data, corrections, out, args.workers, logger)
            completed[name] = _verify(out, ident, parents)
            report.collect(root, meta, completed)
        print(f"Read {root / 'report.md'}", flush=True)
