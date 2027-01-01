"""Read-only input analysis of the change in each policy gap relative to K=4."""

import argparse
import statistics
from pathlib import Path

from rechunk.io import read_json, write_csv, write_text

from . import design, report
from .metrics import METRICS


def contrasts(pairs, seeds, k):
    """Subtract within each fit, then average the changes across fits."""
    for cell in design.CELLS:
        for split in design.SPLITS:
            for a, b in design.PAIRS:
                changes = []
                for fit in seeds:
                    new = pairs[k, fit][cell, split, a, b, k]
                    old = pairs[4, fit][cell, split, a, b, 4]
                    changes.append({m: new[f"delta_{m}"] - old[f"delta_{m}"] for m in METRICS})
                row = {"cell": cell, "type": split, "left": a, "right": b, "k": k, "seeds": seeds}
                for metric in METRICS:
                    values = [change[metric] for change in changes]
                    row[metric] = statistics.fmean(values)
                    row["sd_" + metric] = statistics.stdev(values) if len(values) > 1 else None
                yield row


def compare(root: Path, through=2):
    plan = read_json(root / "manifest.json")
    if plan["stage"] != "stage1" or plan["horizons"] != [4, 8, 2] or through not in (8, 2):
        raise ValueError("Expected Stage 1 results through K=8 or K=2")
    cfg, seeds = plan["source_cfg"], plan["seeds"]
    n = len(cfg["phases"]) * cfg["repeats"]
    counts = {"controlled": n * len(cfg["offsets"]) ** 2, "natural": n, "nominal": cfg["repeats"]}
    intervals = [4, 8, 2] if through == 2 else [4, 8]
    pairs, rates = {}, {}
    for k in intervals:
        tables = []
        for fit in seeds:
            current, pairs[k, fit] = report._seed(root, plan, fit, k, counts)
            tables.append(current)
        rates[k] = report._aggregate(tables, seeds, k, counts)

    rows = [r for k in intervals[1:] for r in contrasts(pairs, seeds, k)]
    lines = [
        "# Frozen policies · Replanning comparison",
        "",
        (
            f"Controlled grid, {counts['controlled']:,} trials per seed. The {len(seeds)} fits "
            "share the same training data, demonstration and goal. Only deployment changes."
        ),
        "",
        "Success in percent at any frame / the final frame, with equal weight per fit.",
        "",
        " · ".join(f"[K={k} details and movies](k{k}/report/report.md)" for k in intervals),
        "",
        "| Dynamics | Policy | " + " | ".join(f"K={k}" for k in sorted(intervals)) + " |",
        "|---|---|" + "---:|" * len(intervals),
    ]
    for cell in design.CELLS:
        for name in design.POLICIES:
            values = [rates[k][cell, "controlled", name] for k in sorted(intervals)]
            rates_text = " | ".join(
                f"{100 * r['mean_success']:.2f} / {100 * r['mean_final_success']:.2f}"
                for r in values
            )
            lines.append(f"| {cell} | {design.DISPLAY.get(name, name)} | {rates_text} |")
    lines += [
        "",
        "## Does the relative advantage change?",
        "",
        (
            "For each seed, subtract the PATCH minus shooting gap at K=4 from the gap at the "
            "indicated K. Positive values mean the change favors PATCH. Values are percentage "
            "points, mean ± sample standard deviation over fits. A single fit has no SD."
        ),
        "",
        "| Dynamics | Training examples | K | Change in any-frame gap | Change in final gap |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        if r["type"] == "controlled" and r["right"] in ("Shooting", "Matched shooting"):
            pool = "All" if r["right"] == "Shooting" else "Shared"
            vals = []
            for field in ("success", "final_success"):
                sd = r["sd_" + field]
                vals.append(
                    f"{100 * r[field]:+.2f}" + (f" ± {100 * sd:.2f}" if sd is not None else "")
                )
            lines.append(f"| {r['cell']} | {pool} | {r['k']} | {vals[0]} | {vals[1]} |")
    dest = "comparison" if through == 2 else "comparison-k8"
    lines += ["", f"[All paired changes across splits, in original units]({dest}.csv)"]
    write_csv(root / (dest + ".csv"), rows)
    write_text(root / (dest + ".md"), "\n".join(lines) + "\n")
    return root / (dest + ".md")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--through", type=int, choices=(8, 2), default=2)
    args = cli.parse_args()
    print(compare(args.root, args.through))
