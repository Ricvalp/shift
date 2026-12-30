"""Summarize paired PATCH policy differences across independent Experiment 1B fits."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from rechunk.artifacts import receipt
from rechunk.io import digest, read_json, write_csv, write_json

_SPLITS = ("controlled", "natural", "nominal")
# Each matched comparison has its own intersection of accepted proposals.
_PAIRS = (
    ("Shooting", "all", "ReCHUNK", "Shooting"),
    ("Shooting", "matched", "Matched PATCH", "Matched shooting"),
    ("Continued BC", "all", "ReCHUNK", "Continued BC"),
    ("Direct", "all", "ReCHUNK", "Direct"),
    ("Direct", "matched", "Paired lift", "Paired direct"),
)
_GROUP = ("cell", "comparator", "pool", "type", "metric")


def _verify(root, meta):
    group = f"pushing-full-{digest(meta)[:10]}"
    hashes = {}
    for cell in ("base", *meta["cells"]):
        parents = {} if cell == "base" else {"base": hashes["base"]}
        record = receipt(root / cell, digest([dict(meta, group=group, cell=cell), parents]))
        if record["parents"] != parents:
            raise ValueError(f"Stale parent in {root / cell}")
        if cell != "base" and not {"policy.csv", "policy-comparison.csv"} <= record["files"].keys():
            raise ValueError(f"Missing policy tables in {root / cell} receipt")
        hashes[cell] = record["checksum"]
    return dict(manifest=digest(meta), checksums=hashes)


def _table(path, *keys):
    result = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in result:
                raise ValueError(f"Duplicate {key} in {path}")
            result[key] = row
    return result


def _rows(root, cell, seed):
    policies = _table(root / cell / "policy.csv", "policy")
    comparisons = _table(root / cell / "policy-comparison.csv", "pool", "type")
    for comparator, pool, patch_name, other_name in _PAIRS:
        a, b = policies[patch_name,], policies[other_name,]
        for r in (a, b):
            fallback = r["policy"] != "Continued BC" and int(r["distinct_labels"]) == 0
            if r["fallback"] != str(fallback):
                raise ValueError(f"Inconsistent fallback flag for {r['policy']}")
        available = a["fallback"] == b["fallback"] == "False"
        if pool == "matched" and a["distinct_labels"] != b["distinct_labels"]:
            raise ValueError("Mismatched paired label counts")
        for split in _SPLITS:
            trials = int(a[split + "_trials"])
            if trials <= 0 or int(b[split + "_trials"]) != trials:
                raise ValueError(f"Mismatched {split} trials")
            for metric in ("success", "final_success"):
                field = f"{split}_{metric}"
                patch, baseline = float(a[field]), float(b[field])
                if not (0 <= patch <= 1 and 0 <= baseline <= 1):
                    raise ValueError(f"Invalid rates for {field}")
                delta = patch - baseline
                if comparator == "Shooting":
                    pair = comparisons[pool, split]
                    if pair["available"] != str(available) or int(pair["trials"]) != trials:
                        raise ValueError(f"Inconsistent shooting pair for {pool}, {split}")
                    if available:
                        recorded = float(pair["delta_" + metric])
                        if not math.isclose(recorded, delta, rel_tol=0, abs_tol=1e-12):
                            raise ValueError(f"Inconsistent paired difference for {field}")
                        delta = recorded
                yield dict(
                    seed=seed,
                    cell=cell,
                    comparator=comparator,
                    pool=pool,
                    type=split,
                    metric=metric,
                    trials=trials,
                    available=available,
                    patch=patch if available else None,
                    baseline=baseline if available else None,
                    delta=delta if available else None,
                )


def _summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in _GROUP)].append(row)
    for key, group in groups.items():
        pairs = [r for r in group if r["available"]]
        summary = dict(zip(_GROUP, key, strict=True))
        summary.update(
            n=len(pairs),
            total_seeds=len(group),
            seeds=[r["seed"] for r in pairs],
            missing_seeds=[r["seed"] for r in group if not r["available"]],
        )
        for field in ("patch", "baseline", "delta"):
            summary["mean_" + field] = statistics.fmean(r[field] for r in pairs) if pairs else None
        summary["sd_delta"] = (
            statistics.stdev(r["delta"] for r in pairs) if len(pairs) > 1 else None
        )
        yield summary


def summarize(roots, out):
    """Verify all inputs before publishing. Each available fit receives weight one."""
    design, sources, rows = None, {}, []
    for root in roots:
        if out.resolve().is_relative_to(root.resolve()):
            raise ValueError("Keep the summary outside its source runs")
        meta = read_json(root / "manifest.json")
        cfg = meta["cfg"]
        if (
            meta["experiment"] != "pushing"
            or meta["profile"] != "full"
            or not {"data_seed", "restarts", "lm_steps"} <= cfg.keys()
            or set(meta["cells"]) != {"exact", *cfg["kinds"]}
            or not set(cfg["kinds"]) <= {"standard", "multistep"}
        ):
            raise ValueError(f"Expected a full pushing --shooting run at {root}")
        current = {k: v for k, v in meta.items() if k not in ("seed", "reuse")}
        if design is not None and digest(design) != digest(current):
            raise ValueError(f"Different experiment settings or environment at {root}")
        design = current
        seed = meta["seed"]
        if seed in sources:
            raise ValueError(f"Duplicate training seed {seed}")
        sources[seed] = _verify(root, meta)
        for cell in meta["cells"]:
            rows.extend(_rows(root, cell, seed))
    if not sources:
        raise ValueError("Provide at least one full run")
    rows.sort(key=lambda r: r["seed"])
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "seeds.csv", rows)
    write_csv(out / "summary.csv", _summary(rows))
    write_json(out / "sources.json", dict(design=design, sources=sources))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots", type=Path, nargs="+", help="Completed full pushing --shooting runs"
    )
    parser.add_argument("--out", type=Path, required=True, help="Fresh report directory")
    args = parser.parse_args()
    summarize(args.roots, args.out)
    print(f"Saved PATCH minus comparator rates and paired deltas in {args.out}")
