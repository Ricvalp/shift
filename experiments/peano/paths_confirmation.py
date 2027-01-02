"""One exact confirmation plan. Reuse shared training across outcomes and selected settings."""

from collections import defaultdict

from rechunk.io import read_json, sha256

from . import paths_lock, pushing, pushing_paths


def configuration(a):
    if (
        a.study != "pushing"
        or a.profile != "full"
        or any((a.confirm, a.intermediate, a.constrained, a.wandb_per_dataset))
        or any(
            v is not None
            for v in (
                a.maneuver,
                a.prediction,
                a.refit_from,
                a.retry_from,
                a.horizons,
                a.kinds,
                a.geometries,
                a.shooting_horizon,
                a.seeds,
                a.data_seed,
                a.shards,
            )
        )
    ):
        raise ValueError("--paths-lock requires pushing --profile full with no design overrides")
    record = paths_lock.load(a.paths_lock)
    return dict(
        study="pushing",
        profile="full",
        confirm=True,
        paths_lock=record,
        seeds=record["protocol"]["seeds"],
        kinds=["exact"],
        geometries=["standard"],
        pulses_mm=list(pushing_paths.PULSES),
        bounded_max_steps=512,
        shards=8,
        wandb=a.wandb,
        project=a.project,
    )


def selected_cells(entry):
    """Group the four independently selected designs by their physical training run."""
    sources = {r["H"]: r["maneuver"] for r in entry["sources"]}
    cells = defaultdict(set)
    for winner in entry["winners"].values():
        h = winner["H"]
        cells[sources[h], h].add((winner["B"], winner["pulse_mm"]))
    return cells


def scope(name, h):
    return f"{name}-h{h}"


def check_reference(path, source):
    """Verify the demonstration and, where applicable, the entire gate definition."""
    import numpy as np

    from .paths_selection import demonstration

    with np.load(path / "reference/data.npz", allow_pickle=False) as data:
        if demonstration(data) != source["demonstration"]:
            raise ValueError(f"Different demonstration at {path}")
    if source["maneuver"] == "passage":
        gate = "reference/gate.json"
        if sha256(path / gate) != source["files"][gate]:
            raise ValueError(f"Different passage geometry at {path}")


def check_grids(root, seed, cfg, source, starts):
    """Match the original controlled rows exactly and pair fresh rows across H and seeds."""
    import numpy as np

    from experiments.pushing_horizons.design import check_groups
    from rechunk.recovery.pushing import ACTION_LIMIT

    from . import paths_selection as selection

    base = root / pushing.base_id(seed)
    heldout = read_json(base / "handoffs.json")
    development = read_json(base / "handoffs-development.json")
    old = pushing_paths.development_grid(cfg)
    check_groups(heldout, cfg)
    check_groups(development, old)
    if selection.controlled(development) != source["controlled"]:
        raise ValueError("Original evaluation handoffs changed since development")
    fresh = selection.controlled(heldout)
    if starts.setdefault("heldout", fresh) != fresh:
        raise ValueError("Different confirmation handoffs across fits or prediction lengths")
    with np.load(root / "reference/data.npz", allow_pickle=False) as data:
        u = data["u"][0]
    # Reject collapsed interventions, including different offsets that saturated to
    # the same applied command sequence. Eight draws must share that sequence.
    for (phase, q, rows), (prev, step, prior) in zip(heldout, development, strict=True):
        if (phase, q) != (prev, step):
            raise ValueError("Different phase order across grids")
        if phase == "nominal":
            continue
        commands, states = {}, {}
        nominal = u[q - cfg["K"] : q]
        for r in rows + prior:
            if r["type"] == "controlled":
                offset = (r["dx"], r["dy"])
                applied = np.asarray(r["prefix"], dtype=float)
                if applied.shape != (cfg["K"], 2) or not np.isfinite(applied).all():
                    raise ValueError("Invalid applied prefix")
                if offset not in commands:
                    commands[offset] = np.clip(nominal + offset, -ACTION_LIMIT, ACTION_LIMIT)
                if not np.array_equal(commands[offset], applied):
                    raise ValueError(
                        "Applied prefix does not match the nominal commands and offset"
                    )
                state = np.asarray(r["state"], dtype=float)
                if (
                    state.shape != (8,)
                    or not np.isfinite(state).all()
                    or not np.array_equal(states.setdefault(offset, state), state)
                ):
                    raise ValueError(
                        "Invalid or different controlled states across inference draws"
                    )
        if len(commands) != 98 or len(np.unique(list(commands.values()), axis=0)) != 98:
            raise ValueError(f"Overlapping or collapsed controlled interventions at {phase}")
    return {"": (heldout, cfg), "development": (development, old)}


def inner(config, name, h):
    """Ordinary path workers operate on one H, with a second evaluation of each trained policy."""
    entry = config["paths_lock"]
    pairs = set()
    for study in entry["selections"].values():
        pairs.update(selected_cells(study).get((name, h), ()))
    if not pairs:
        raise ValueError(f"No locked setting at {name}, H={h}")
    return dict(
        {k: v for k, v in config.items() if k != "paths_lock"},
        maneuver=name,
        prediction=h,
        horizons=sorted({b for b, _ in pairs}),
        locked_cells=sorted(pairs),
        lock_id=entry["checksum"],
    )


def graph(config):
    """One base per motion, H and fit. Train all comparators at each distinct winning cell."""
    entries = config["paths_lock"]["selections"]
    tasks = defaultdict(list)
    by_cell = defaultdict(list)
    for name, h in sorted({k for study in entries.values() for k in selected_cells(study)}):
        prefix = scope(name, h)
        for stage in pushing_paths.graph(inner(config, name, h)):
            if stage["name"] == "report":
                continue
            for t in stage["tasks"]:
                key = f"{prefix}/{t['id']}"
                parents = [f"{prefix}/{p}" for p in t["depends"]]
                tasks[t["stage"]].append(dict(t, id=key, depends=parents, motion=name, H=h))
                cell = (t["B"], t["pulse_mm"]) if t.get("B") else None
                by_cell[name, h, cell].append(key)
    for outcome in pushing_paths.NAMES:
        parents = []
        for (name, h), cells in sorted(selected_cells(entries[outcome]).items()):
            for cell in [None, *sorted(cells)]:
                parents.extend(by_cell[name, h, cell])
        tasks["outcomes"].append(
            dict(stage="outcomes", id=f"outcomes/{outcome}", outcome=outcome, depends=parents)
        )
    tasks["report"].append(
        dict(stage="report", id="report", depends=[t["id"] for t in tasks["outcomes"]])
    )
    stages = []
    for key in ("reference", "inputs", "teacher", "student", "outcomes", "report"):
        after = [stages[-1]["name"]] if stages else []
        stages.append(
            dict(name=key, tasks=tasks[key], after=after, gpu=key in ("inputs", "student"))
        )
    return stages


def run(root, config, task):
    if task["stage"] in ("outcomes", "report"):
        from . import paths_confirmation_report as report

        if task["stage"] == "report":
            return report.overview(root, config, task)
        return report.outcome(root, config, task)
    local = task.copy()
    name, h = local.pop("motion"), local.pop("H")
    prefix = scope(name, h)
    local["id"] = task["id"].removeprefix(prefix + "/")
    local["depends"] = [p.removeprefix(prefix + "/") for p in task["depends"]]
    path = root / prefix
    settings = inner(config, name, h)
    entry = config["paths_lock"]["selections"][name]
    source = next(s for s in entry["sources"] if s["H"] == h)
    if task["stage"] == "reference":
        pushing_paths.reference(path, settings, local)
        return check_reference(path, source)
    pushing.run(path, settings, local)
    if task["stage"] == "inputs":
        # Catch changed or overlapping starts before any teacher or student job.
        check_grids(path, local["seed"], pushing.settings(settings), source, {})
