"""Paired physical replay. Only a frozen learned model enters the corrective solve."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np

from experiments.boundary.methods import NUMERIC, Window
from rechunk.artifacts import Journal
from rechunk.geometry.options import Options
from rechunk.io import digest, read_json, write_json
from rechunk.recovery import pendulum as plant
from rechunk.recovery import swing
from rechunk.recovery.transport import dynamics


def constrained_attempt(start, bank, data, model, truth, cfg, horizon):
    i, t = start["episode"], start["time"]
    x = data["x"][i, t : t + horizon + 1]
    u = data["u"][i, t : t + horizon]
    q = np.asarray(start["query"])
    info = dict(
        start=start["start"],
        radius=start["radius"],
        one_step=start["one_step_status"],
        method="constrained",
        restart=0,
        horizon=horizon,
    )
    try:
        # Start on the feasible model replay. Window transports both the start
        # and the target to reach the *recorded* endpoint, as in swing.correct.
        window = Window(model, x[0], u, target=x[-1], S=3.0, options=Options(**cfg["solver"]))
        result = window.correct(q, "constrained")
        diag = result.diagnostics.copy()
        # The full nested QP traces can dwarf the actual commands. Keep the
        # final rejected trial, costs, rank and failure point on every failure.
        trace = diag.pop("trace", [])
        if trace and not result.ok:
            diag["last_trial"] = trace[-1]
        info.update(
            solver_reason=result.reason,
            diagnostics=diag,
            expert_model_miss=model.distance(window.nominal, x[-1]),
        )
        row = swing._attempt(
            model,
            truth,
            q,
            x,
            u,
            result.u,
            info,
            bank["epsilon"],
            bank["envelope"],
            min(cfg["K"], horizon),
        )
    except NUMERIC as exc:
        # As in 1A, an unavailable proposal remains in the denominator.
        row = dict(
            info,
            model_valid=False,
            valid=False,
            reason=type(exc).__name__,
            numerical_error=str(exc),
        )
    row["first"] = row["model_valid"]  # a single constrained proposal
    return row


def evaluate(start, bank, data, model, bc, cfg, cached_baselines):
    truth = dynamics(plant)
    rows = [constrained_attempt(start, bank, data, model, truth, cfg, h) for h in cfg["horizons"]]
    playable = [r for r in rows if "actions" in r]
    if playable:
        prefixes = [np.zeros((0, 1))] + [np.asarray(r["actions"]) for r in playable]
        steps = cfg["frames"] - start["time"]
        counts, hold = swing.branches(truth, bc, np.asarray(start["query"]), prefixes, steps)
        for j, r in enumerate(playable, 1):
            r.update(
                delta=int(counts[j] - counts[0]),
                base_occupancy=float(counts[0] / steps),
                occupancy=float(counts[j] / steps),
                hold=bool(hold[j]) if steps >= 100 else None,
            )
    if not cached_baselines:
        # Original 1A solver, restart order, physical audit and frozen-BC handoff.
        # Check-model selection is a separate CCIL-only diagnostic in the source.
        rows.extend(swing.evaluate_start(start, bank, data, model, [], bc, cfg))
    return rows


def _initialize(context):
    import torch

    global _inputs
    torch.set_num_threads(1)
    _inputs = context


def _worker(start):
    return evaluate(start, *_inputs)


def _pending(pending, workers, context):
    if workers == 1 or len(pending) < 2:
        for s in pending:
            yield evaluate(s, *context)
        return
    with ProcessPoolExecutor(
        max_workers=min(workers, len(pending)),
        mp_context=get_context("spawn"),
        initializer=_initialize,
        initargs=(context,),
    ) as pool:
        yield from pool.map(_worker, pending, chunksize=1)


def generate(out, workers, bank, data, model, bc, cfg, cached_baselines, logger):
    """Single writer. Never mix partially completed attempts from different fits."""
    from rechunk.io import sha256

    binding = dict(model=sha256(out / "model.pt"), bank=digest(bank))
    marker = out / "frozen.json"
    journal = out / "candidates.jsonl"
    if marker.exists():
        if read_json(marker) != binding:
            raise ValueError("Frozen weights or bank changed since the first attempt")
    elif journal.exists():
        raise ValueError("Missing checkpoint binding for the attempt journal")
    else:
        write_json(marker, binding)
    log = Journal(journal)
    starts = bank["starts"]
    if log.rows.keys() - {str(s["start"]) for s in starts}:
        raise ValueError("Unexpected start in candidate journal")
    pending = [s for s in starts if str(s["start"]) not in log.rows]
    context = (bank, data, model, bc, cfg, cached_baselines)
    results = _pending(pending, workers, context)
    for s in pending:
        rows = log.get(str(s["start"]), partial(next, results))
        metrics = dict(starts=len(log.rows))
        for r in rows:
            if r["method"] == "constrained":
                metrics[f"accepted_h{r['horizon']}"] = int(r["model_valid"])
        logger.metrics("progress", metrics)
        if len(log.rows) == 1 or len(log.rows) % 10 == 0 or len(log.rows) == len(starts):
            print(f"  {len(log.rows)}/{len(starts)} starts", flush=True)
    # Exhaust the iterator to join spawned workers before reporting.
    if next(results, None) is not None:
        raise RuntimeError("Too many results for the start bank")
    return [r for s in starts for r in log.rows[str(s["start"])]]
