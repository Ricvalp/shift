"""Read the completed constrained study, without opening journals for append."""

import hashlib
import json
from math import fsum, isfinite
from pathlib import Path

from rechunk.io import digest, read_json
from rechunk.recovery.cli import PUSHING

from . import pushing, state
from .pushing_bounds import PULSES

ORIGINAL_CAP = 128


def step_limit(label, cap):
    """Only exhausted bounded paths can benefit from a larger accepted-step budget."""
    diag = label.get("diagnostics", {})
    if label["accepted"] or label["reason"] != "integration" or not diag.get("bounded_attempted"):
        return False
    last = diag["attempts"][-1]
    detail = last["detail"]
    if not isinstance(detail, dict) or detail.get("detail") != "accepted step limit":
        return False
    if (
        last["stage"] != "bounded"
        or last["reason"] != "integration"
        or diag["smooth_reason"] != "bounds"
        or diag["bounded_failure"] != "integration"
        or diag.get("bounded_max_steps", cap) != cap
        or last["accepted_steps"] != cap
        or not 0 < detail["s"] < 1
    ):
        raise ValueError(f"Inconsistent step limit for proposal {label['id']}")
    return True


def decisions(root: Path, task: dict) -> list[dict]:
    """Read exactly the bytes inventoried in the original constrained shard receipt."""
    key = task["id"]
    receipt = read_json(state.marker(root, key))
    checksum = receipt.pop("checksum")
    filename = "candidates.jsonl"
    raw = (root / key / filename).read_bytes()
    if (
        receipt["task"] != key
        or digest(receipt) != checksum
        or hashlib.sha256(raw).hexdigest() != receipt["files"].get(filename)
        or not raw.endswith(b"\n")
    ):
        raise ValueError(f"Changed or incomplete journal for {key}")
    labels = []
    for line in raw.splitlines():
        record = json.loads(line)
        label = record["value"]
        if (
            record["hash"] != digest(label)
            or record["id"] != f"constrained-{label['id']}"
            or label["method"] != "constrained"
            or label["geometry"] != "standard"
            or type(label["accepted"]) is not bool
            or label["accepted"] != (label["reason"] == "ok")
        ):
            raise ValueError(f"Invalid decision in {key}")
        labels.append(label)
    return labels


def _validate_config(config):
    if (
        config["study"] != "pushing"
        or config["profile"] != "full"
        or config.get("pulses_mm") != list(PULSES)
        or config.get("confirm")
        or config.get("intermediate")
        or config.get("shooting_horizon") is not None
        or "bounded_max_steps" in config
    ):
        raise ValueError("Expected a completed full pushing --constrained study")


def _check_condition(root, task):
    """The original plan stores the resolved numerical options in each worker directory."""
    info = read_json(root / task["id"] / "condition.json")
    cfg = info["cfg"]
    if (
        info["job"] != task
        or (cfg["K"], cfg["H"], cfg["B"]) != (4, 16, 16)
        or cfg["geometry"] != "standard"
        or cfg["pulse_mm"] != task["pulse_mm"]
        or cfg["solver"]["max_steps"] != ORIGINAL_CAP
        or "bounded_max_steps" in cfg
    ):
        raise ValueError(f"Wrong constrained teacher configuration for {task['id']}")


def _validate_label(task, label, i):
    cost = label["cost"]
    if (
        type(label["id"]) is not int
        or label["id"] != i
        or label["time"] != PUSHING["train_times"][i // (2 * PUSHING["draws"])]
        or label["condition"] != ("natural", "assisted")[i % 2]
        or not isfinite(cost["solver_seconds"])
        or cost["solver_seconds"] < 0
        or any(type(cost[k]) is not int or cost[k] < 0 for k in ("model_calls", "derivative_calls"))
    ):
        raise ValueError(f"Invalid proposal or cost at {task['id']} index {i}")


def scan(root: Path, *, verify_files=False):
    """Select all original cap failures and account for the entire proposal budget.

    Planning verifies the receipt graph and hashes only the journals it reads.
    The compute node validates all source files before freezing retry inputs.
    """
    plan = state.load(root)
    cfg = plan["config"]
    _validate_config(cfg)
    if plan["stages"] != pushing.graph(cfg):
        raise ValueError("Unexpected constrained pushing task graph")
    state.verify(root, plan, full=verify_files, require_all=True)
    teachers = next(stage["tasks"] for stage in plan["stages"] if stage["name"] == "teacher")
    pairs = len(PUSHING["train_times"]) * PUSHING["draws"]
    pools = {}
    cases = []
    for task in teachers:
        if task["method"] != "constrained":
            continue
        if verify_files:
            _check_condition(root, task)
        seed, radius = task["seed"], task["pulse_mm"]
        costs = pools.setdefault((seed, radius), [])
        indices = (
            2 * pair + offset
            for pair in range(task["shard"], pairs, cfg["shards"])
            for offset in (0, 1)
        )
        for i, label in zip(indices, decisions(root, task), strict=True):
            _validate_label(task, label, i)
            costs.append((label["accepted"], label["cost"]))
            if step_limit(label, ORIGINAL_CAP):
                cases.append(
                    {
                        "seed": seed,
                        "pulse_mm": radius,
                        "id": i,
                        "time": label["time"],
                        "teacher": task["id"],
                        "label_hash": digest(label),
                    }
                )
    baseline = [
        {
            "seed": seed,
            "pulse_mm": radius,
            "attempted": len(rows),
            "accepted": sum(ok for ok, _ in rows),
            "seconds": fsum(cost["solver_seconds"] for _, cost in rows),
            "model_calls": sum(cost["model_calls"] for _, cost in rows),
            "derivative_calls": sum(cost["derivative_calls"] for _, cost in rows),
        }
        for (seed, radius), rows in sorted(pools.items())
    ]
    cases.sort(key=lambda c: (c["seed"], c["pulse_mm"], c["id"]))
    return plan, cases, baseline
