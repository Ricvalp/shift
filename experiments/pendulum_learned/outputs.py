"""Model acceptance, independent physical recovery, paired counts and task-space playback."""

import csv
import math

import numpy as np

from experiments.boundary.methods import NUMERIC
from rechunk.io import read_json, write_csv, write_json, write_text
from rechunk.recovery import diagnostics, pendulum
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.transport import dynamics

from .report import METHODS, summarize

DISPLAY = dict(
    unchanged="Unchanged",
    shooting="Shooting",
    direct="Direct",
    fixed="Fixed metric",
    lift="PATCH",
    constrained="Constrained PATCH",
)


def check_audits(rows, epsilon):
    """Check both gates against the recorded errors, including the imported baselines."""
    for r in rows:
        key = (r["start"], r["method"], r["horizon"], r["restart"])
        if "actions" not in r:
            if r["model_valid"] or r["valid"]:
                raise ValueError(f"Missing actions for accepted or recovered proposal {key}")
            continue
        u = np.asarray(r["actions"])
        if u.shape != (r["horizon"], 1) or not np.isfinite(u).all() or abs(u).max() > 3.0:
            raise ValueError(f"Invalid command sequence {key}")
        miss = r["model_miss"]
        if not (math.isfinite(miss) and 0 <= miss) or r["model_valid"] != (
            r["model_envelope_ok"] and miss <= epsilon
        ):
            raise ValueError(f"Inconsistent model acceptance {key}")
        if r["valid"] is None:
            if "audit_error" not in r:
                raise ValueError(f"Missing audit explanation {key}")
            continue
        errors = [r["end_error"], r["refined_miss"]]
        if not all(math.isfinite(e) and e >= 0 for e in errors) or r["valid"] != (
            r["envelope_ok"] and max(errors) <= epsilon
        ):
            raise ValueError(f"Inconsistent physical replay {key}")


def examples(rows):
    """Choose matching model-accepted attempts before looking at physical success."""
    chosen = {}
    for method in ("constrained", "shooting", "lift"):
        chosen[method] = {
            (r["start"], r["horizon"]): r for r in rows if r["method"] == method and r["first"]
        }

    # Longest joint example, then lowest start ID. Fall back to an individually
    # accepted clip per available method if there is no overlap with shooting.
    def order(key):
        return (-key[1], key[0])

    overlap = chosen["constrained"].keys() & chosen["shooting"].keys()
    pair = min(overlap, key=order, default=None)
    for attempts in chosen.values():
        if attempts:
            yield attempts[pair if pair in attempts else min(attempts, key=order)]


def pair_controls(rows, controls, bank, frames):
    """Keep the original counts and use a common frozen-BC control for utility.

    CPU inference can use different matrix kernels at different batch sizes.
    Any discrepancy in the uncorrected branch must be visible in the report.
    """

    def count(fraction, steps):
        x = fraction * steps
        if not (0 <= x <= steps and abs(x - round(x)) < 1e-9):
            raise ValueError("Invalid upright frame count")
        return round(x)

    changed = set()
    for r in rows:
        if "actions" not in r:
            continue
        i = r["start"]
        steps = frames - bank["starts"][i]["time"]
        observed = count(r["occupancy"], steps)
        original = count(r["base_occupancy"], steps)
        reference = count(controls[i], steps)
        if observed - original != r["delta"]:
            raise ValueError(f"Inconsistent upright-step gain at start {i}")
        if original != reference:
            changed.add(i)
        r.update(
            raw_delta=r["delta"],
            raw_base_occupancy=r["base_occupancy"],
            delta=observed - reference,
            base_occupancy=controls[i],
        )
    return sorted(changed)


def save_cell(out, rows, bank, data, model, cfg, logger, controls):
    check_audits(rows, bank["epsilon"])
    changed = pair_controls(rows, controls, bank, cfg["frames"])
    write_json(out / "control-discrepancies.json", changed)
    logger.metrics("audit", dict(control_discrepancies=len(changed)))
    tables = summarize(rows, bank, cfg)
    for table, records in tables.items():
        write_csv(out / f"{table}.csv", records)
    for r in tables["coverage"]:
        logger.metrics(f"recovery/{r['scope']}/{r['method']}", r)
    for r in tables["paired"]:
        logger.metrics(f"paired/{r['scope']}/vs_{r['comparator']}", r)
    diagnostics.rejection_counts(rows, out, logger)
    # The source CCIL bootstrap selection is a separate diagnostic and never
    # enters this comparison. Keep every restart for independent inspection.
    fields = (
        "start",
        "horizon",
        "method",
        "restart",
        "first",
        "radius",
        "reason",
        "solver_reason",
        "model_valid",
        "model_miss",
        "valid",
        "end_error",
        "refined_miss",
        "envelope_ok",
        "audit_error",
        "expert_model_miss",
        "end_prediction_error",
        "handoff_benefit",
        "end_benefit",
        "jac_relative",
        "delta",
        "occupancy",
        "base_occupancy",
        "raw_delta",
        "raw_base_occupancy",
        "hold",
    )
    write_csv(out / "attempts.csv", ({k: r.get(k) for k in fields} for r in rows))
    truth = dynamics(pendulum)
    clips = []
    for r in examples(rows):
        s = bank["starts"][r["start"]]
        i, t, h, q = s["episode"], s["time"], r["horizon"], np.asarray(s["query"])
        u = np.asarray(r["actions"])
        clip = dict(method=r["method"], start=s["start"], horizon=h, restart=r["restart"])
        clips.append(clip)
        try:
            tracks = dict(
                Expert=data["x"][i, t : t + h + 1],
                Unchanged=truth.path(q, data["u"][i, t : t + h]),
                Predicted=model.path(q, u),
                Realized=truth.path(q, u),
            )
        except NUMERIC as exc:
            clip["unavailable"] = str(exc)
            continue
        logger.movie(
            f"{r['method']}-accepted-s{s['start']}-h{h}",
            tracks,
            dt=pendulum.DT,
            comparison=("Predicted", "Realized"),
        )
    write_json(out / "clips.json", clips)
    # validation() always contributes a forecast, even when no teacher is accepted.
    write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))


def collect(root, meta, completed):
    """Rebuild the overview from verified immutable per-model tables."""
    tables = {}
    for table in ("coverage", "paired", "episodes", "validation"):
        records = []
        for name, cell in meta["cells"].items():
            if name in completed:
                with (root / name / f"{table}.csv").open(newline="") as f:
                    records.extend(dict(model=cell["kind"], **r) for r in csv.DictReader(f))
        tables[table] = records
        write_csv(root / f"{table}.csv", records)
    pending = [name for name in meta["cells"] if name not in completed]
    n = meta["comparison"]["starts"]
    lines = [
        "# Pendulum recovery with learned dynamics",
        "",
        f"{meta['profile'].capitalize()} profile. Each method uses the same {n} starts, "
        "eight training demonstrations, torque limit ±3 and recorded expert endpoints.",
        "",
        "Pending models include " + ", ".join(pending) + "."
        if pending
        else "All three models completed.",
        "",
        "## Verified starts",
        "",
        "Any horizon counts a start once if at least one horizon passes both physical replays. "
        "First commits to the shortest model-accepted horizon. Each horizon uses the first "
        "model-accepted restart. Useful recoveries also increase upright frames over frozen BC.",
        "",
        "| World model | Method | Accepted at any B | Recovered at any B | Useful at any B | Missing audit¹ | First | B=64 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    counts = {(r["model"], r["method"], r["scope"]): r for r in tables["coverage"]}
    for name, cell in meta["cells"].items():
        if name not in completed:
            continue
        k = cell["kind"]
        for m in METHODS:
            a = counts[k, m, "any"]
            lines.append(
                f"| [{k}]({name}/motion.html) | {DISPLAY[m]} | {a['accepted']} | "
                f"{a['recovered']} | {a['useful']} | {a['audit_missing']} | "
                f"{counts[k, m, 'first']['recovered']} | {counts[k, m, 'h64']['recovered']} |"
            )
    for name in completed:
        changes = read_json(root / name / "control-discrepancies.json")
        if changes:
            lines.extend(
                [
                    "",
                    f"{name} had {len(changes)} starts with differing BC frame "
                    "counts across batches. Utility uses the archived BC control.",
                ]
            )
    lines.extend(
        [
            "",
            "¹ Accepted starts with an unresolved physical audit and no verified recovery.",
            "",
            "## Constrained PATCH on paired starts",
            "",
            "| World model | Scope | Comparator | Both | Constrained only | Comparator only | Neither verified | Gain (pp) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in tables["paired"]:
        if r["scope"] in ("any", "first", "h64"):
            lines.append(
                f"| {r['model']} | {r['scope']} | {DISPLAY[r['comparator']]} | "
                f"{r['both']} | {r['constrained_only']} | {r['baseline_only']} | "
                f"{r['neither']} | {float(r['gain_pp']):+.2f} |"
            )
    lines.extend(
        [
            "",
            "All gains use verified counts divided by all starts. The horizons and "
            "perturbations share demonstrations. See [episode sensitivity](episodes.csv) "
            "before interpreting small differences. Only the corrective teachers are compared. "
            "Student policy training requires a separate study.",
            "",
        ]
    )
    write_text(root / "report.md", "\n".join(lines))
    write_json(root / "progress.json", dict(completed=completed, pending=pending))
