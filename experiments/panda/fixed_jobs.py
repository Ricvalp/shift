"""Reconstruct paired native handoffs and evaluate the fixed-gripper restriction."""

from pathlib import Path

import numpy as np

from experiments.peano import design
from rechunk.io import read_json, write_csv, write_json

from . import panda
from . import study_collection as collection
from .fixed_gripper import inspect_parent
from .mjx_backend import Chart, Dynamics
from .study_data import B, K, native, reference


def rebuild(m, ref, original, fit, cfg):
    """Change only the finger commands, then measure the resulting native state."""
    expected = {
        f"s{fit}-t{t}-{draw}-{kind}": (phase, t, kind)
        for phase, times in cfg["train_times"].items()
        for t in times
        for draw in range(cfg["train_draws"])
        for kind in ("natural", "assisted")
    }
    if cfg["profile"] == "fixed-gripper-smoke":
        expected[f"s{fit}-fixture"] = ("approach", 40, "fixture")
    if len(original) != len(expected) or {r["id"] for r in original} != expected.keys():
        raise ValueError("Expected the complete frozen Panda proposal bank")
    chart = Chart(m, native(m, ref, 0))
    bank = []
    for row in original:
        phase, t, kind = expected[row["id"]]
        q = t + K
        if (row["phase"], row["t"], row["q"], row["kind"]) != (phase, t, q, kind):
            raise ValueError(f"Changed timing or identity for {row['id']}")
        old = np.asarray(row["prefix"], dtype=float)
        if old.shape != (K, 8) or not np.all(np.abs(old) <= 1):
            raise ValueError("Invalid source prefix")
        prefix = old.copy()
        prefix[:, 7] = ref["u"][t:q, 7]
        # Never copy a state, feature, native baseline or outcome from the other arm.
        identity = {k: row[k] for k in ("id", "phase", "t", "q", "kind", "requested_mm")}
        item = collection.observe(
            m, ref, chart, dict(identity, prefix=prefix, original_finger=old[:, 7])
        )
        if not np.isclose(item["state"]["ctrl"][7], ref["ctrl"][q, 7], rtol=0, atol=1e-12):
            raise ValueError("Native handoff missed the demonstrated finger setpoint")
        bank.append(item)
    return bank


def prepare(cfg, fit, out, log, m, ref):
    src = Path(cfg["fixed_source"]["root"])
    identity, parent = inspect_parent(src, design.software())
    if identity != cfg["fixed_source"]:
        raise ValueError("Source changed since the fixed-gripper plan was created")
    original = read_json(src / f"collection/s{fit}.json")
    if original != collection.bank_from_shards(src, parent, fit):
        raise ValueError("Original collection does not match the solver journals")
    fixed = rebuild(m, ref, original, fit, cfg)
    write_json(out / "original.json", original)
    write_json(out / "proposals.json", fixed)
    shifts = []
    for left, right in zip(original, fixed, strict=True):
        change = np.max(np.abs(right["prefix"][:, 7] - right["original_finger"]))
        delta = right["state"]["qpos"][9:12] - left["state"]["qpos"][9:12]
        shifts.append(
            dict(
                id=right["id"],
                phase=right["phase"],
                kind=right["kind"],
                max_finger_command_change=change,
                cube_shift_mm=1000 * np.linalg.norm(delta),
                original_gripper_mm=left["shift_mm"],
                fixed_gripper_mm=right["shift_mm"],
            )
        )
    write_csv(out / "handoffs.csv", shifts)
    log.metrics(
        "inputs",
        dict(
            proposals=len(fixed),
            changed_fingers=sum(int(s["max_finger_command_change"] > 0) for s in shifts),
            max_cube_shift_mm=max(s["cube_shift_mm"] for s in shifts),
        ),
    )


def candidate(m, ref, dyn, row, methods, settings):
    from .fixed_sensitivity import diagnose

    record = collection.attempt(m, ref, dyn, row, methods, settings, fixed_gripper=True)
    if "lift" in methods:
        # Probe both initial equations independently, after the solve so the
        # diagnostic cannot influence its decisions or counted solver work.
        t, q = row["t"], row["q"]
        x = dyn.encode(native(m, ref, t))
        for fixed in (False, True):
            prefix = np.array(row["prefix"], dtype=float, copy=True)
            if not fixed:
                prefix[:, 7] = row["original_finger"]
            key = "fixed" if fixed else "original"
            values = diagnose(
                dyn, x, ref["u"][t:q], prefix, ref["u"][q : q + B], settings["solver"], fixed=fixed
            )
            record.setdefault("initial", {})[key] = values
    return record


def initial_report(root, cfg, fit, out, bank, log):
    pairs = {}
    for i in range(cfg["shards"]):
        records = collection.read_records(root / f"teacher/s{fit}/transport/{i}/candidates.jsonl")
        for key, record in records.items():
            pairs[key] = record["initial"]
    rows = []
    for proposal in bank:
        key = proposal["id"]
        for condition in ("original", "fixed"):
            diag = pairs[key][condition]
            brief = {
                k: v
                for k, v in diag.items()
                if not isinstance(v, (list, dict)) and k != "group_residuals"
            }
            components = diag.get("group_residuals") or {}
            rows.append(
                dict(
                    id=key,
                    phase=proposal["phase"],
                    kind=proposal["kind"],
                    variant=condition,
                    **brief,
                    **{f"residual_{k}": v for k, v in components.items()},
                )
            )
    write_json(out / "initial.json", pairs)
    write_csv(out / "initial.csv", rows)
    summary = []
    for phase in cfg["train_times"]:
        for variant in ("original", "fixed"):
            part = [r for r in rows if r["variant"] == variant and r["phase"] == phase]
            counts = dict(
                total=len(part),
                solved=sum(r["reason"] == "ok" for r in part),
                incompatible=sum(r["reason"] == "incompatible" for r in part),
                unstable_rank=sum(r["reason"] == "unstable_rank" for r in part),
            )
            log.metrics(f"initial/{variant}/{phase}", counts)
            summary.append(dict(phase=phase, variant=variant, **counts))
    return summary


def dispatch(root, cfg, task, out, log):
    stage, fit = task["stage"], task["fit"]
    if stage == "inputs":
        return prepare(cfg, fit, out, log, panda.model(), reference())
    if stage == "teacher":
        m, ref = panda.model(), reference()
        dyn = Dynamics(m, native(m, ref, 0))
        return collection.generate(root, cfg, task, out, log, m, ref, dyn, candidate=candidate)
    if stage != "report":
        raise ValueError(stage)
    from .fixed_report import compare

    collection.collect(root, cfg, out, log)
    original = read_json(root / f"inputs/s{fit}/original.json")
    bank = read_json(out / f"s{fit}.json")
    summary = initial_report(root, cfg, fit, out, bank, log)
    compare(original, bank, out, log, initial=summary)
