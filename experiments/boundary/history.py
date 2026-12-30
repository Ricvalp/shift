"""Read-only, receipt-bound historical inputs and matched comparison.

A completed torque extension refers to immutable parents. It does not contain
a second copy of the training archive or the bank. Verify that link before
treating the arrays as identical. No inference, simulation, or tracker here.
"""

import csv
import hashlib
import json
from contextlib import contextmanager

import numpy as np

from rechunk.artifacts import receipt
from rechunk.io import ROOT, code_id, digest, read_json, sha256


def fingerprints(data):
    return {
        k: dict(
            shape=list(a.shape),
            dtype=a.dtype.str,
            sha256=hashlib.sha256(np.ascontiguousarray(a)).hexdigest(),
        )
        for k, a in data.items()
    }


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def key(s):
    return tuple(s[k] for k in ("episode_id", "time", "radius", "direction", "redraws"))


def _csv(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


@contextmanager
def _snapshot(root, extension):
    # Reject a changed receipt/manifest even when every individual file was
    # well formed. Completed stage directories are immutable by contract.
    stages = {"extension": root} if extension else {s: root / s for s in ("base", "exact")}
    paths = [p / "DONE.json" for p in stages.values()]
    paths.append(root / ("run.json" if extension else "manifest.json"))
    before = {p: sha256(p) for p in paths}
    meta = read_json(paths[-1])
    if meta["experiment"] != "pendulum":
        raise ValueError("Not a Pendulum run")
    if extension:
        parents = meta["parents"]
        spec = {
            k: meta[k]
            for k in (
                "experiment",
                "profile",
                "cfg",
                "seed",
                "device",
                "code",
                "dependencies",
                "cells",
                "cell",
                "group",
                "historical_sha256",
            )
            if k in meta
        }
    else:
        meta["group"] = f"pendulum-{meta['profile']}-{digest(meta)[:10]}"
        parents = {}
    records = {}
    for stage, path in stages.items():
        info = spec if extension else dict(meta, cell=stage)
        ident = digest([info, parents])
        rec = receipt(path, ident)
        if rec["parents"] != parents:
            raise ValueError(f"{path} stale parents")
        if "run.json" not in rec["files"] or read_json(path / "run.json")["id"] != ident:
            raise ValueError(f"{path} missing stage settings")
        records[stage] = rec
        parents = {**parents, stage: rec["checksum"]}
    yield meta, records
    if {p: sha256(p) for p in paths} != before:
        raise ValueError(f"{root} changed during audit")


def _require(record, *files):
    missing = set(files) - record["files"].keys()
    if missing:
        raise ValueError(f"Unverified inputs {sorted(missing)}")


def master(root):
    with _snapshot(root, False) as (meta, records):
        _require(records["base"], "data.npz", "model.pt")
        _require(records["exact"], "bank.json")
        data = load_arrays(root / "base/data.npz")
        bank = read_json(root / "exact/bank.json")
        src = dict(
            path=str(root.resolve()),
            manifest=meta,
            parents={s: r["checksum"] for s, r in records.items()},
            arrays=fingerprints(data),
            bank=digest(bank),
            checkpoint=records["base"]["files"]["model.pt"],
        )
    return src, bank, data


def _read_candidates(path, bank, horizons, check_attempts, extension=False):
    attempts = iter(_csv(path / "attempts.csv")) if check_attempts else None
    ids = {s["start"]: key(s) for s in bank["starts"]}
    if len(set(ids.values())) != len(bank["starts"]) or len(ids) != len(bank["starts"]):
        raise ValueError("Duplicate historical bank key")
    rows = {}
    with (path / "candidates.jsonl").open() as f:
        for line in f:
            entry = json.loads(line)
            if digest(entry["value"]) != entry["hash"]:
                raise ValueError("Bad journal hash")
            for r in entry["value"]:
                if entry["id"] != str(r["start"]):
                    raise ValueError("Wrong journal key")
                if attempts is not None:
                    a = next(attempts, None)
                    if a is None or any(
                        a[k] != ("" if r.get(k) is None else str(r[k]))
                        for k in (
                            "start",
                            "horizon",
                            "method",
                            "restart",
                            "reason",
                            "model_valid",
                            "valid",
                            "first",
                        )
                    ):
                        raise ValueError("Journal and attempts disagree")
                if r["method"] not in ("lift", "direct"):
                    continue
                k = (ids[r["start"]], r["horizon"], r["method"])
                if (
                    k in rows
                    or r.get("restart", 0 if extension else None) != 0
                    or r.get("first", r["model_valid"]) != r["model_valid"]
                ):
                    raise ValueError(f"Bad single-proposal attempt {k}")
                rows[k] = dict(
                    start=r["start"],
                    reason=r["reason"],
                    recovered=bool(r["model_valid"] and r["valid"]),
                    actions=digest(r.get("actions")),
                    model_valid=r["model_valid"],
                    valid=r["valid"],
                    delta=r.get("delta"),
                )
    if attempts is not None and next(attempts, None) is not None:
        raise ValueError("Trailing attempts")
    if {(i, h) for i, h, m in rows if m == "lift"} != {
        (i, h) for i in ids.values() for h in horizons
    }:
        raise ValueError("Incomplete lift key set")
    return rows


def _rates(rows):
    lift = {(i, h): r for (i, h, m), r in rows.items() if m == "lift"}
    starts = {i for i, h in lift}
    yes = {i for (i, h), r in lift.items() if r["recovered"]}
    multi = {i for (i, h), r in lift.items() if r["recovered"] and h > 1}
    rejected = [(i, h) for (i, h), r in lift.items() if h > 1 and r["reason"] == "bounds"]
    return dict(
        starts=len(starts),
        recovered=len(yes),
        fraction=len(yes) / len(starts),
        includes_one_step=any(h == 1 for i, h in lift),
        multi_recovered=len(multi),
        multi_attempts=sum(h > 1 for i, h in lift),
        torque_rejections=len(rejected),
        direct_recovers=sum(rows[i, h, "direct"]["recovered"] for i, h in rejected)
        if all((i, h, "direct") in rows for i, h in rejected)
        else None,
    )


def _study(root, parent=None):
    ext = (root / "run.json").exists() and not (root / "manifest.json").exists()
    with _snapshot(root, ext) as (m, records):
        cfg = m["cfg"]
        if ext:
            if (
                parent is None
                or m["parents"] != parent[0]["receipts"]
                or cfg["source_group"] != parent[0]["group"]
            ):
                raise ValueError("Unknown torque extension parents")
            if cfg["extension_sha256"] != sha256(ROOT / "experiments/pendulum_torque.py"):
                raise ValueError("Cannot verify interpretation of historical extension")
            bank, data = parent[1:3]
            bc = parent[0]["checkpoint"]
            path = root
            rec = records["extension"]
            mode = "verified parent arrays, implicit single lift restart"
        else:
            _require(records["base"], "data.npz", "model.pt")
            _require(records["exact"], "bank.json")
            data = load_arrays(root / "base/data.npz")
            bank = read_json(root / "exact/bank.json")
            bc = records["base"]["files"]["model.pt"]
            path = root / "exact"
            rec = records["exact"]
            mode = "stored arrays"
        _require(rec, "candidates.jsonl")

        def has(name):
            return name in rec["files"]

        rows = _read_candidates(path, bank, cfg["horizons"], has("attempts.csv"), extension=ext)
        rates = _rates(rows)
        if has("coverage.csv"):
            r = next(r for r in _csv(path / "coverage.csv") if r["method"] == "lift")
            if (int(r["starts"]), int(r["recovered_starts"])) != (
                rates["starts"],
                rates["recovered"],
            ):
                raise ValueError("Coverage disagrees with journal")
        if ext and has("pairs.csv"):
            ids = {s["start"]: key(s) for s in bank["starts"]}
            seen = set()
            for r in _csv(path / "pairs.csv"):
                k = ids[int(r["start"])], int(r["horizon"]), "lift"
                if k in seen or any(
                    str(table[k]["recovered"]) != r[f"recovered_{c}"]
                    for c, table in [(3, parent[3]), (4, rows)]
                ):
                    raise ValueError("Paired statuses disagree")
                seen.add(k)
            if seen != {k for k in rows if k[-1] == "lift"}:
                raise ValueError("Incomplete pairs")
        if ext and has("summary.csv"):
            r = next(r for r in _csv(path / "summary.csv") if r["horizon"] == "any")
            if rates["recovered"] != int(r["recovered_4"]) or rates["starts"] != int(r["starts"]):
                raise ValueError("Summary disagrees with journal")
        default = 3 if m["code"] == code_id() else "unknown"
        limits = {
            k: cfg.get(f, default)
            for k, f in zip(
                "DCSP",
                ("expert_limit", "torque_limit", "action_scale", "policy_limit"),
                strict=True,
            )
        }
        report = dict(
            path=str(root),
            group=m["group"],
            receipts={s: r["checksum"] for s, r in records.items()},
            code=m["code"],
            current_source=m["code"] == code_id(),
            mode=mode,
            cfg=cfg,
            dependencies=m["dependencies"],
            fit_seed=m["seed"],
            checkpoint=bc,
            limits=limits,
            bank=digest(bank),
            arrays=fingerprints(data),
            rates=rates,
            inputs={
                n: rec["files"].get(n, "unknown")
                for n in (
                    "bank.json",
                    "attempts.csv",
                    "coverage.csv",
                    "candidates.jsonl",
                    "pairs.csv",
                    "summary.csv",
                )
            },
        )
    return report, bank, data, rows


def compare(left, right):
    a, b = left[0], right[0]
    x, y = left[3], right[3]
    starts = [{key(s): s for s in side[1]["starts"]} for side in (left, right)]
    keys = sorted(starts[0].keys() & starts[1].keys())
    aligned = [k for k in keys if np.array_equal(starts[0][k]["query"], starts[1][k]["query"])]

    def outcomes(r, i):
        return {h for j, h, m in r if m == "lift" and i == j and r[j, h, m]["recovered"]}

    def horizons(r, i):
        return {h for j, h, m in r if m == "lift" and i == j}

    paired = [k for k in aligned if horizons(x, k) == horizons(y, k)]
    switches = {"both": [], "old_only": [], "new_only": [], "neither": []}
    for k in paired:
        u, v = outcomes(x, k), outcomes(y, k)
        switches["both" if u and v else "old_only" if u else "new_only" if v else "neither"].append(
            starts[0][k]["start"]
        )
    equal = {k: np.array_equal(left[2][k], right[2][k]) for k in left[2].keys() & right[2].keys()}
    return dict(
        array_equality=equal,
        same_policy=a["checkpoint"] == b["checkpoint"],
        same_bank=a["bank"] == b["bank"],
        matched_keys=len(keys),
        identical_queries=len(aligned),
        matched_starts=len(paired),
        transitions={k: len(v) for k, v in switches.items()},
        gained_ids=switches["new_only"],
        lost_ids=switches["old_only"],
        config_diff={
            k: [a["cfg"].get(k, "unknown"), b["cfg"].get(k, "unknown")]
            for k in a["cfg"].keys() | b["cfg"].keys()
            if a["cfg"].get(k) != b["cfg"].get(k)
        },
    )


def snapshot(source, comparison):
    output = dict(
        metric="lift, first model-valid restart, physically verified at any included horizon",
        schema=1,
        ignored={},
        status="unknown / reconstruction only",
    )
    studies = []
    for name, p in (("original", source), ("comparison", comparison)):
        try:
            s = _study(p, studies[0] if studies else None)
        except (OSError, ValueError, TypeError, KeyError, StopIteration, ZeroDivisionError) as e:
            output["ignored"][name] = f"{p}: {type(e).__name__} {e}"
            s = None
        if s:
            output[name] = s[0]
        studies.append(s)
    if all(studies):
        output["paired"] = compare(*studies)
        output["status"] = "verified historical records; independent rerun pending"
    return output, studies


def audit(source, comparison):
    return snapshot(source, comparison)[0]
