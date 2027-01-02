"""One independently resumable run for a maneuver and FM prediction length."""

from itertools import product

from rechunk.io import write_json

from . import pushing
from . import pushing_bounds as bounds

NAMES = ("original", "s-curve", "switch", "double-rotation", "passage")
LENGTHS = {16: (8, 12, 16), 32: (16, 24, 32)}
PULSES = (50, 80)
METHODS = {**bounds.PRIMARY, "direct": "Direct"}


def graph(config):
    """Share each FM base, handoff bank and continued BC across all B and radii."""
    seeds, shards = config["seeds"], config["shards"]
    lengths = config["horizons"]
    if (
        config["maneuver"] not in NAMES
        or config["study"] != "pushing"
        or config["kinds"] != ["exact"]
        or config["geometries"] != ["standard"]
        or tuple(config["pulses_mm"]) != PULSES
        or config["bounded_max_steps"] != 512
        or not lengths
        or not set(lengths) <= set(LENGTHS[config["prediction"]])
    ):
        raise ValueError("Maneuvers require exact dynamics, standard geometry and valid B for H")
    ref = {"id": "reference", "stage": "reference", "depends": []}
    pairs = list(product(lengths, PULSES))
    if "locked_cells" in config:
        pairs = [p for p in pairs if p in config["locked_cells"]]
        if not pairs or len(pairs) != len(config["locked_cells"]):
            raise ValueError("Invalid locked correction lengths or radii")
    inputs, teachers, policies = [], [], []
    for fit in seeds:
        base = pushing.base_id(fit)
        inputs.append(dict(stage="inputs", id=base, kind="base", seed=fit, depends=["reference"]))
        for method, name in (("base", "Base"), ("continued", "Continued BC")):
            policies.append(pushing._student(fit, "shared", 0, "standard", method, name, shards))
        for i, (b, radius), method in product(range(shards), pairs, METHODS):
            teachers.append(
                dict(
                    stage="teacher",
                    id=pushing._teacher_id(fit, "exact", b, "standard", method, i, radius),
                    seed=fit,
                    kind="exact",
                    B=b,
                    geometry="standard",
                    method=method,
                    shard=i,
                    pulse_mm=radius,
                    depends=[base],
                )
            )
        cohorts = [(m, p) for m, p in METHODS.items()]
        cohorts.extend((bounds.POOLS[p][0], p) for p in bounds.MATCHED["constrained"])
        if "locked_cells" in config:
            cohorts.extend(bounds.EQUAL.items())
            cohorts.extend(("constrained", name) for name in bounds.COPIES.values())
        for (b, radius), (method, name) in product(pairs, cohorts):
            policies.append(
                pushing._student(fit, "exact", b, "standard", method, name, shards, pulse_mm=radius)
            )
    report = dict(
        stage="report", id="report", depends=[t["id"] for t in [ref] + inputs + teachers + policies]
    )
    return [
        dict(name="reference", tasks=[ref], after=[], gpu=False),
        dict(name="inputs", tasks=inputs, after=["reference"], gpu=True),
        dict(name="teacher", tasks=teachers, after=["inputs"], gpu=False),
        dict(name="student", tasks=policies, after=["teacher"], gpu=True),
        dict(name="report", tasks=[report], after=["student"], gpu=False),
    ]


def settings(config, cfg):
    from rechunk.recovery import pushing_paths

    schedule = pushing_paths.settings(config["maneuver"])
    h = config["prediction"]
    times = schedule["train_times"]
    if (
        len(set(times)) != 6
        or len(times) != 6
        or min(times) < 0
        or max(times) + cfg["K"] + h > schedule["steps"]
        or set(times).intersection(schedule["phases"].values())
        or any(t < 0 or t + cfg["K"] + 8 > schedule["steps"] for t in schedule["phases"].values())
    ):
        raise ValueError("Incomplete expert windows or invalid handoff times")
    if "locked_cells" in config:
        cfg = dict(
            cfg,
            development_offsets=cfg["offsets"],
            offsets=list(pushing.CONFIRM_OFFSETS),
            offsets_y=list(pushing.CONFIRM_Y),
        )
    return dict(
        cfg,
        **schedule,
        maneuver=config["maneuver"],
        H=h,
        B=config["horizons"][0],
        train_pulse=PULSES[0] / 1000,
        pulses_mm=config["pulses_mm"],
        bounded_max_steps=config["bounded_max_steps"],
    )


def development_grid(cfg):
    """Keep deployment and learned weights fixed for the secondary grid."""
    development = dict(cfg)
    development["offsets"] = development.pop("development_offsets")
    del development["offsets_y"]
    return development


def reference(root, config, task):
    """Validate the demonstration before allocating any GPU for this experiment."""
    from rechunk.recovery import cli, pushing_passage, pushing_paths, telemetry
    from rechunk.recovery.gallery import write_gallery
    from rechunk.recovery.pushing import DT

    out = root / task["id"]
    name = config["maneuver"]
    cfg = pushing.settings(config)
    data = pushing_paths.data(name)
    audit = pushing_paths.audit(name, data)
    x, u = data["x"][0], data["u"][0]
    media = {}
    if name == "passage":
        gate = pushing_passage.design(x, u)
        checks = pushing_passage.score(x, u, gate)
        if checks["collision"] or not checks["crossed"] or checks["clearance_m"] < gate["margin_m"]:
            raise ValueError("Expert must clear the passage with the prescribed margin")
        audit.update(checks)
        write_json(out / "gate.json", gate)
        media["gate"] = gate
    cli._save_data(out, data)
    write_json(out / "audit.json", audit)
    group = pushing.tracking_group(config)
    info = dict(
        cfg=cfg,
        profile=config["profile"],
        seed=cfg["data_seed"],
        run_name=f"{name}-h{cfg['H']}-expert",
        cells={"reference": {"kind": "exact"}},
    )
    (out / "metrics.jsonl").unlink(missing_ok=True)
    with telemetry.session(config["wandb"], "pushing", out, group, "reference", info) as logger:
        logger.metrics("expert", audit)
        logger.movie("expert", {"Expert": x}, goal=data["goal"], dt=DT, **media)
    write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))


def annotate_handoffs(groups, data, cfg):
    """Account for wall hits before the policy takes control, once per base."""
    import numpy as np

    from rechunk.recovery import pushing as plant
    from rechunk.recovery import pushing_passage
    from rechunk.recovery.transport import dynamics

    x, u = data["x"][0], data["u"][0]
    gate, k = cfg["gate"], cfg["K"]
    if x[0, 2] > gate["left"]:
        raise ValueError("Passage must begin before the gate")
    for _, q, rows in groups:
        t = q - k if q else 0
        # The inherited prefix is the expert up to t, then the actual K inputs.
        clean = pushing_passage.score(x[: t + 1], u[:t], gate)
        gaps = np.full(len(rows), float(clean["clearance_m"]))
        if q:
            commands = np.stack([r["prefix"] for r in rows])
            path = dynamics(plant).path(x[t], commands)
            if commands.shape != (len(rows), k, 2) or not np.allclose(
                path[:, -1], [r["state"] for r in rows], atol=1e-12, rtol=0
            ):
                raise ValueError("Prefix does not reach the saved handoff")
            gaps = np.minimum(gaps, pushing_passage.score(path, commands, gate)["clearance_m"])
        for row, gap in zip(rows, gaps, strict=True):
            row.update(prefix_clearance_m=float(gap), prefix_collision=bool(gap <= 0))


def passage_rows(folder, groups, gate):
    """Score the entire trial including the inherited prefix, never censoring a handoff."""
    import numpy as np

    from rechunk.recovery import pushing as plant
    from rechunk.recovery import pushing_passage

    for j, (_, _, rows) in enumerate(groups):
        with np.load(folder / f"eval-{j}.npz", allow_pickle=False) as archive:
            x, u = archive["x"], archive["u"]
            final = plant.goal_error(x[:, -1], archive["goal"]) <= 1
        gaps = pushing_passage.score(x, u, gate)["clearance_m"]
        for row, gap, end, ok in zip(rows, gaps, x[:, -1], final, strict=True):
            before = row["prefix_clearance_m"]
            if not np.isfinite(before) or row["prefix_collision"] != (before <= 0):
                raise ValueError("Inconsistent prefix clearance")
            gap = min(before, float(gap))
            # The complete path starts on the near side even for late handoffs.
            crossed = bool(end[2] >= gate["right"])
            yield dict(
                clearance_m=gap,
                collision=gap <= 0,
                crossed=crossed,
                safe_final_success=bool(ok and crossed and gap > 0),
            )


def passage_scores(folder, groups, gate):
    """Replay the swept geometry at reduction and match trial ordering in _scores."""
    import csv
    from collections import defaultdict

    import numpy as np

    from .pushing_report import _bool

    scores = defaultdict(lambda: defaultdict(list))
    ordered = (
        (j, i, phase, row["type"])
        for j, (phase, _, rows) in enumerate(groups)
        for i, row in enumerate(rows)
    )
    with (folder / "evaluation.csv").open() as stream:
        for (j, i, phase, split), saved, extra in zip(
            ordered, csv.DictReader(stream), passage_rows(folder, groups, gate), strict=True
        ):
            if (int(saved["group"]), int(saved["row"]), saved["type"]) != (j, i, split):
                raise ValueError(f"Unpaired passage trial at {folder}")
            for key, value in extra.items():
                if key == "clearance_m":
                    agrees = np.isclose(float(saved[key]), value, atol=1e-12, rtol=0)
                else:
                    agrees = _bool(saved[key]) == value
                if not agrees:
                    raise ValueError(f"Incorrect {key} in {folder}, group {j}, row {i}")
                scores[split][key].append(value)
                if split == "controlled":
                    scores[phase][key].append(value)
    return {s: {k: np.asarray(v) for k, v in values.items()} for s, values in scores.items()}
