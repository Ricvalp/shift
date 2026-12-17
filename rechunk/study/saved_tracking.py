"""Re-emit a completed training or aggregate run without scientific execution."""

import re

from .. import tracking
from ..artifacts import receipt
from ..io import read_json
from .report_tracking import log_report
from .training_tracking import log_arms, log_calibration, replay_model


def publish(m, out, mode, *, figures=False):
    if mode == "disabled":
        raise ValueError("Choose --wandb offline or --wandb online to publish a saved run")
    record = read_json(out / "run.json")
    done = receipt(out, record["id"], "small")
    files = done["files"]
    if "run.json" not in files or record["manifest"] != m["manifest"]:
        raise ValueError("Saved output belongs to another manifest")
    task = record.get("task")
    through = record.get("through")
    histories = {}
    if task is None:
        if through not in ("physical", "labels", "eval"):
            raise ValueError("Expected a completed aggregate")
        if "diagnostics.json" not in files or (through == "eval" and "recovery.json" not in files):
            raise ValueError("Incomplete report receipt")
    else:
        stage = task["stage"]
        if figures or stage not in tracking.STAGES or task not in m["rows"][stage]:
            raise ValueError("Expected a wm, base or post row. Figures require a report.")
        if task["id"] != record["id"]:
            raise ValueError("Wrong task ID")
        if stage == "post":
            if "arms.json" not in files:
                raise ValueError("Missing arm ledger in receipt")
            table = read_json(out / "arms.json")
            models = {r["model"]: r["curve"] for name, r in table.items() if name != "base"}
            for code, prefix in models.items():
                if not re.fullmatch("bc|[0-9a-f]{64}", code):
                    raise ValueError("Unexpected post-training model ID")
                rel = f"models/{code}/training.json"
                if rel not in files or prefix in histories:
                    raise ValueError("Missing or duplicate post-training history")
                histories[prefix] = read_json(out / rel)
        else:
            if "training.json" not in files or (stage == "wm" and "calibration.json" not in files):
                raise ValueError("Incomplete training receipt")
            histories[stage] = read_json(out / "training.json")
    tracking.preflight(mode)
    with tracking.session(mode, m, out, task=task, through=through, replay=True) as tracker:
        if task is None:
            tracker.send(log_report, out, through=through, figures=figures)
            return
        for prefix, report in histories.items():
            tracker.send(replay_model, prefix, report)
        if stage == "post":
            tracker.send(log_arms, table, models)
        if stage == "wm":
            tracker.send(log_calibration, out / "calibration.json")
