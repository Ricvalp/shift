"""Choose one development setting per teacher from complete maneuver reports."""

import csv
import hashlib
import io
import json
import re
from itertools import product
from pathlib import Path

from rechunk.io import digest, read_json

from . import pushing, state
from .pushing_paths import LENGTHS, METHODS, NAMES, PULSES

SEEDS = tuple(range(3321, 3326))
TRIALS = 3 * 7 * 7 * 8
MAX_LABELS = 2 * 6 * 16


def required(outcome):
    if outcome not in NAMES:
        raise ValueError(f"Unknown pushing outcome {outcome!r}")
    # The H=32 original-motion policies were scored both with and without walls.
    if outcome == "original":
        return [("original", 16), ("passage", 32)]
    return [(outcome, 32)]


def metric(outcome):
    return "safe_final_success" if outcome == "passage" else "final_success"


def demonstration(data):
    """Canonical identity of the motion, actions and goal, independent of NPZ metadata."""
    return digest({k: data[k] for k in ("x", "u", "goal")})


def controlled(groups):
    """Natural starts depend on the trained base. Wall diagnostics affect only scoring."""
    return digest(
        [
            (phase, q, r["dx"], r["dy"], r["draw"], r["prefix"], r["state"])
            for phase, q, rows in groups
            for r in rows
            if r["type"] == "controlled"
        ]
    )


def _count(row, field):
    """Undo the mean of booleans in seeds.csv. Never rank rounded percentages."""
    p = float(row[field])
    if not 0 <= p <= 1 or p != round(p * TRIALS) / TRIALS:
        raise ValueError(f"Invalid controlled {field} rate {p}")
    return round(p * TRIALS)


def _rates(raw, plan, metric):
    from .pushing_report import _bool

    expected = {
        (t["seed"], t["B"], t.get("pulse_mm"), t["policy"])
        for stage in plan["stages"]
        if stage["name"] == "student"
        for t in stage["tasks"]
    }
    rates = {}
    reader = csv.DictReader(io.StringIO(raw.decode()))
    fields = {"seed", "B", "pulse_mm", "policy", "kind", "geometry", "split", "trials"}
    fields.update(("fallback", "labels", "success", "final_success"))
    passage = plan["config"]["maneuver"] == "passage"
    if passage:
        fields.update(("safe_final_success", "collision", "crossed"))
    header = reader.fieldnames or []
    if not fields.issubset(header) or len(set(header)) != len(header):
        raise ValueError("Missing or repeated controlled report fields")
    for r in reader:
        if r["split"] != "controlled":
            continue
        seed, b = int(r["seed"]), int(r["B"])
        radius = int(r["pulse_mm"]) if r["pulse_mm"] else None
        key = (seed, b, radius, r["policy"])
        n, labels, fallback = int(r["trials"]), int(r["labels"]), _bool(r["fallback"])
        if (
            key not in expected
            or key in rates
            or r["geometry"] != "standard"
            or r["kind"] != ("exact" if b else "shared")
            or n != TRIALS
            or not 0 <= labels <= (MAX_LABELS if b else 0)
            or fallback != bool(b and not labels)
        ):
            raise ValueError(f"Invalid or duplicate controlled result for {key}")
        final = _count(r, "final_success")
        if final > _count(r, "success"):
            raise ValueError(f"Inconsistent controlled events for {key}")
        successes = final
        if passage:
            safe, hit, crossed = (
                _count(r, k) for k in ("safe_final_success", "collision", "crossed")
            )
            # Safe is the intersection of final, crossed and collision-free events.
            if not final + crossed - n - hit <= safe <= min(final, crossed, n - hit):
                raise ValueError(f"Inconsistent passage events for {key}")
            if metric == "safe_final_success":
                successes = safe
        rates[key] = dict(
            seed=seed, successes=successes, trials=n, fallback=fallback, labels=labels
        )
    if rates.keys() != expected:
        raise ValueError("Missing controlled results")
    return rates


def _read(root, plan, metric):
    """Verify the receipt DAG and hash the exact bytes used, without reading checkpoints."""
    import numpy as np

    from experiments.pushing_horizons.design import check_groups

    cfg = plan["config"]
    h = cfg["prediction"]
    if (
        cfg["profile"] != "full"
        or cfg["confirm"]
        or cfg["seeds"] != list(SEEDS)
        or cfg["horizons"] != list(LENGTHS[h])
        or not 1 <= cfg["shards"] <= 96
        or not all(plan["software"].get(k) for k in ("core", "extensions", "dependencies"))
        or "locked_cells" in cfg
        or "paths_lock" in cfg
        or plan["stages"] != pushing.graph(cfg)
    ):
        raise ValueError(f"Expected a complete full development plan at {root}")
    verified = state.verify(root, plan, require_all=True, full=False)
    files = {}

    def checked(task, filename):
        receipt = read_json(state.marker(root, task))
        previous = receipt.pop("checksum")
        path = root / task / filename
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if (
            not (digest(receipt) == previous == verified[task])
            or receipt["files"].get(filename) != checksum
        ):
            raise ValueError(f"Changed development artifact at {path}")
        files[f"{task}/{filename}"] = checksum
        return raw

    with np.load(io.BytesIO(checked("reference", "data.npz")), allow_pickle=False) as data:
        demo = demonstration(data)
    if cfg["maneuver"] == "passage":
        checked("reference", "gate.json")
    settings = pushing.settings(cfg)
    starts = set()
    for seed in SEEDS:
        groups = json.loads(checked(pushing.base_id(seed), "handoffs.json"))
        check_groups(groups, settings)
        if sum(r["type"] == "controlled" for _, _, rows in groups for r in rows) != TRIALS:
            raise ValueError("Unexpected controlled handoff count")
        starts.add(controlled(groups))
    if len(starts) != 1:
        raise ValueError("Different controlled starts across fit seeds")
    rates = _rates(checked("report", "seeds.csv"), plan, metric)
    source = dict(
        maneuver=cfg["maneuver"],
        H=h,
        run_id=plan["run_id"],
        software=digest(plan["software"]),
        receipt=verified["report"],
        files=files,
        demonstration=demo,
        controlled=starts.pop(),
    )
    return source, rates


def _scores(h, rates):
    # Only the native, all-accepted policy enters each teacher's ranking.
    for method, b, radius in product(METHODS, LENGTHS[h], PULSES):
        fits = [rates[s, b, radius, METHODS[method]] for s in SEEDS]
        successes = sum(f["successes"] for f in fits)
        trials = TRIALS * len(SEEDS)
        yield dict(
            method=method,
            H=h,
            B=b,
            pulse_mm=radius,
            successes=successes,
            trials=trials,
            rate=successes / trials,
            fallbacks=sum(f["fallback"] for f in fits),
            by_seed=fits,
        )


def _winners(scores):
    def rank(r):
        return -r["successes"], r["H"], r["B"], r["pulse_mm"]

    result = {}
    for method in METHODS:
        best = min((r for r in scores if r["method"] == method), key=rank)
        result[method] = {k: best[k] for k in ("H", "B", "pulse_mm")}
    return result


def _validate(selection):
    outcome, sources = selection["outcome"], selection["sources"]
    if (
        selection["seeds"] != list(SEEDS)
        or selection["metric"] != metric(outcome)
        or [(s["maneuver"], s["H"]) for s in sources] != required(outcome)
    ):
        raise ValueError("Wrong development sources, seeds or metric")
    files = {"reference/data.npz", "report/seeds.csv"}
    files.update(f"{pushing.base_id(s)}/handoffs.json" for s in SEEDS)
    for source in sources:
        checksums = [
            source[k] for k in ("run_id", "software", "receipt", "demonstration", "controlled")
        ]
        expected = files | ({"reference/gate.json"} if source["maneuver"] == "passage" else set())
        if source["files"].keys() != expected or not all(
            re.fullmatch("[a-f0-9]{64}", x) for x in checksums + list(source["files"].values())
        ):
            raise ValueError("Incomplete development provenance")
    for field in ("software", "demonstration", "controlled"):
        if len({s[field] for s in sources}) != 1:
            raise ValueError(f"Different {field} across prediction lengths")

    # Rebuild the entire ordered grid from seed counts so a partial lock cannot pass.
    scores = []
    for _, h in required(outcome):
        rates = {}
        for r in selection["scores"]:
            if r["H"] != h:
                continue
            for fit in r["by_seed"]:
                if (
                    type(fit["successes"]) is not int
                    or not 0 <= fit["successes"] <= TRIALS
                    or fit["trials"] != TRIALS
                    or type(fit["labels"]) is not int
                    or not 0 <= fit["labels"] <= MAX_LABELS
                    or fit["fallback"] is not (fit["labels"] == 0)
                ):
                    raise ValueError("Invalid controlled seed counts")
                rates[fit["seed"], r["B"], r["pulse_mm"], METHODS[r["method"]]] = fit
        scores.extend(_scores(h, rates))
    if digest(scores) != digest(selection["scores"]) or digest(_winners(scores)) != digest(
        selection["winners"]
    ):
        raise ValueError("Inconsistent development scores or winners")


def validate(selection):
    """Validate a serialized decision without access to the original run directories."""
    try:
        _validate(selection)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Malformed or incomplete development selection") from exc


def select(roots, outcome):
    """Verify archived development runs and independently maximize operational success."""
    expected = required(outcome)
    plans = [(Path(root), state.load(Path(root))) for root in roots]
    plans.sort(key=lambda pair: pair[1]["config"].get("prediction", 0))
    if [(p["config"].get("maneuver"), p["config"].get("prediction")) for _, p in plans] != expected:
        raise ValueError(f"Expected exactly these development sources for {outcome}: {expected}")
    sources, scores = [], []
    for root, plan in plans:
        source, rates = _read(root, plan, metric(outcome))
        sources.append(source)
        scores.extend(_scores(source["H"], rates))
    result = dict(
        outcome=outcome,
        metric=metric(outcome),
        seeds=list(SEEDS),
        sources=sources,
        scores=scores,
        winners=_winners(scores),
    )
    validate(result)
    return result
