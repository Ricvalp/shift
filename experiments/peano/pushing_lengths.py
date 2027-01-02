"""Read-only comparison of the two prediction lengths on the original push."""

import argparse
import csv
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from rechunk.io import digest, read_json, sha256

from . import pushing, state
from .pushing_report import _bool


def _read(root, name, h):
    plan = state.load(root)
    cfg = plan["config"]
    if (
        cfg.get("maneuver") != name
        or cfg["prediction"] != h
        or 16 not in cfg["horizons"]
        or pushing.graph(cfg) != plan["stages"]
    ):
        raise ValueError(f"Expected {name} with H={h} and a B=16 control")
    verified = state.verify(root, plan, full=False, require_all=True)

    def checked(task, filename):
        record = read_json(state.marker(root, task))
        record.pop("checksum")
        path = root / task / filename
        if digest(record) != verified[task] or sha256(path) != record["files"][filename]:
            raise ValueError(f"Modified inputs at {path}")
        return path

    with np.load(checked("reference", "data.npz"), allow_pickle=False) as data:
        demo = digest({k: data[k] for k in ("x", "u", "goal")})
    # Strip passage-only diagnostics and exclude learner-generated natural handoffs.
    controlled = {}
    for seed in cfg["seeds"]:
        groups = read_json(checked(pushing.base_id(seed), "handoffs.json"))
        controlled[seed] = [
            (group, q, row["dx"], row["dy"], row["draw"], row["prefix"], row["state"])
            for group, q, rows in groups
            for row in rows
            if row["type"] == "controlled"
        ]
    protocol = digest([plan["software"], cfg["profile"], cfg["seeds"], demo, controlled])
    rates = {}
    with checked("report", "seeds.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["split"] != "controlled" or int(r["B"]) not in (0, 16):
                continue
            key = (int(r["B"]), r["pulse_mm"], r["policy"], int(r["seed"]))
            n = int(r["trials"])
            p = float(r["final_success"])
            if (
                key in rates
                or n <= 0
                or n != len(controlled[key[-1]])
                or not 0 <= p <= 1
                or not isclose(p * n, round(p * n), abs_tol=1e-8, rel_tol=0)
            ):
                raise ValueError(f"Invalid rate for {key}")
            rates[key] = None if _bool(r["fallback"]) else p
    expected = {
        (task["B"], str(task.get("pulse_mm", "")), task["policy"], task["seed"])
        for stage in plan["stages"]
        if stage["name"] == "student"
        for task in stage["tasks"]
        if task["B"] in (0, 16)
    }
    if rates.keys() != expected:
        raise ValueError("Missing or unexpected controlled results")
    return protocol, cfg["seeds"], rates


def compare(short, long):
    left, seeds, a = _read(short, "original", 16)
    right, other, b = _read(long, "passage", 32)
    if left != right or seeds != other or a.keys() != b.keys():
        raise ValueError("Different protocols, demonstrations, fit seeds or controlled starts")
    lines = [
        "# Original push · prediction length at B=16 and K=4",
        "",
        "Ordinary final pose success on controlled starts, ignoring the virtual walls. "
        "H changes the base, clean windows, learner proposals and sampling noise. "
        "Differences and descriptive 95% intervals are paired by fit seed. A BC fallback "
        "makes the affected comparison unavailable.",
        "",
        "| mm/s | Policy | H=16 % | H=32 % | Difference (pp) | 95% interval |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for horizon, radius, policy in sorted({k[:3] for k in a}):
        keys = [(horizon, radius, policy, s) for s in seeds]
        x, y = ([scores[k] for k in keys] for scores in (a, b))
        row = f"| {radius or '—'} | {policy} |"
        if None in x + y:
            lines.append(row + " — | — | BC fallback | — |")
            continue
        deltas = [
            100 * (long_rate - short_rate) for short_rate, long_rate in zip(x, y, strict=True)
        ]
        diff = mean(deltas)
        interval = "—"
        if len(seeds) > 1:
            width = t.ppf(0.975, len(seeds) - 1) * stdev(deltas) / sqrt(len(seeds))
            interval = f"[{diff - width:+.2f}, {diff + width:+.2f}]"
        lines.append(
            row + f" {100 * mean(x):.2f} | {100 * mean(y):.2f} | {diff:+.2f} | {interval} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("short", type=Path)
    cli.add_argument("long", type=Path)
    args = cli.parse_args()
    print(compare(args.short, args.long))
