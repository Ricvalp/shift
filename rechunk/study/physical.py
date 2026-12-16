"""Open-loop physical audit on the predeclared stratified screen, no test-time tuning."""

from functools import partial
import numpy as np
from ..artifacts import Journal
from ..io import digest, read_json, write_json
from ..pusht import branch
from .coordinates import Scale, errors


def trace(ep, t, prefix, chunk, scale):
    sim = branch(ep, t)
    q = t + len(prefix)
    result = dict(ended=None, measurements={}, states=[])
    for u in prefix:
        if sim.done:
            break
        sim.step(u)
        result["states"].append(sim.state())
    if sim.t == q:
        result["query"] = sim.state()
    for i, u in enumerate(chunk, 1):
        if sim.done:
            break
        sim.step(u)
        result["states"].append(sim.state())
        if i in (4, 8, 16):
            result["measurements"][str(i)] = errors(sim.history, ep.physical_history(q + i), scale)
    if sim.done:
        result["ended"] = sim.t - q
    return result


def compare(attempt, base, corrected, scale):
    metrics = attempt["metrics"]
    result = dict(
        id=attempt["id"],
        accepted=attempt["accepted"],
        method=attempt["method"],
        phase=attempt["phase"],
        condition=attempt["condition"],
        draw=attempt["draw"],
        corrected=corrected if attempt["accepted"] else None,
        base_end=base["ended"],
        corrected_end=corrected["ended"],
        saturation=None,
        delta={},
        predicted={},
        missing={},
    )
    if "query" in base:
        if digest(base["query"]) != digest(corrected["query"]):
            raise RuntimeError("Physical audit branch mismatch")
        if "query_raw" in metrics:
            result["prediction_error"] = errors(
                base["query"]["history"], metrics["query_raw"], scale
            )
    for k in ("4", "8", "16"):
        left = base["measurements"].get(k)
        right = corrected["measurements"].get(k)
        if left is not None and right is not None:
            result["delta"][k] = left["pose_rms"] - right["pose_rms"]
        else:
            result["missing"][k] = "native_success_before_measurement"
            result["delta"][k] = None if attempt["accepted"] else 0.0
        p = metrics.get("predicted", {}).get(k)
        if p:
            result["predicted"][k] = p["unchanged"]["pose_rms"] - p["corrected"]["pose_rms"]
    return result


def physical(cfg, out, ep, bank, screen):
    b = read_json(bank / "bank.json")
    scale = Scale.load(b["scale"])
    attempts = read_json(screen / "attempts.json")["rows"]
    journal = Journal(out / "journal" / "physical.jsonl")
    rows, raw = [], {}
    for a in attempts:
        if a["method"] not in ("lift", "direct"):
            continue
        slot = b["slots"][a["draw"]]
        prop = slot["proposals"][a["condition"]]
        t = a["t"]
        run = partial(trace, ep, t, prop["applied"], scale=scale)
        original = journal.get(prop["id"], partial(run, ep.actions[t + 4 : t + 20]))
        raw[prop["id"]] = original
        changed = (
            journal.get(a["id"], partial(run, a["label"]["chunk"])) if a["accepted"] else original
        )
        row = compare(a, original, changed, scale)
        row.update(proposal=prop["id"], saturation=bool(np.any(prop["saturated"])))
        rows.append(row)
    if len(rows) != cfg["screen"] * 4:
        raise ValueError("Incomplete physical screen")
    write_json(out / "physical.json", dict(rows=rows, unchanged=raw))
