"""Reconcile each locked outcome and report the entire prespecified family together."""

import csv
from collections import defaultdict
from math import sqrt
from statistics import stdev

import numpy as np
from scipy.stats import t

from rechunk.io import atomic, read_json, write_csv, write_json, write_text
from rechunk.recovery import telemetry
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.pushing import DT

from . import paths_confirmation as confirmation
from . import paths_contrasts as contrasts
from . import paths_selection as selection
from . import pushing, pushing_paths, pushing_windows
from . import pushing_paths_report as paths

METHOD = {v: k for k, v in contrasts.POLICIES.items()}


def _collect(root, config, entry, writer):
    """Read only the union of the four winners for this outcome, including controls."""
    results, tables, starts, movies = {}, defaultdict(list), {}, []
    for (name, h), pairs in sorted(confirmation.selected_cells(entry).items()):
        path = root / confirmation.scope(name, h)
        local = confirmation.inner(config, name, h)
        cfg = pushing.settings(local)
        source = next(s for s in entry["sources"] if s["H"] == h)
        confirmation.check_reference(path, source)
        gate = None
        if entry["outcome"] == "passage":
            gate = cfg["gate"] = read_json(path / "reference/gate.json")
        stages = {s["name"]: s["tasks"] for s in pushing_paths.graph(local)}
        audit = defaultdict(list)
        for seed in config["seeds"]:
            grids = confirmation.check_grids(path, seed, cfg, source, starts)
            for task, subdir, scores, count, fallback in paths.verified_policies(
                path, cfg, local, stages, seed, gate, audit, grids, sorted(pairs)
            ):
                grid = subdir or "heldout"
                b, r, method = task["B"], task.get("pulse_mm"), METHOD[task["policy"]]
                key = (grid, seed, h, b, r, method)
                if key in results:
                    raise ValueError(f"Duplicate confirmation fit {key}")
                identity = dict(
                    grid=grid, seed=seed, H=h, B=b, pulse_mm=r, method=method, fallback=fallback
                )
                paths._trials(writer, grids[subdir][0], scores, identity)
                for values in scores.values():
                    values["labels"] = count
                results[key] = scores, fallback
        for key, rows in audit.items():
            tables[key].extend(dict(H=h, **r) for r in rows)
        movies.append((path, h, stages["student"], pairs, gate))
    return results, tables, movies


def _movies(logger, seed, movies):
    """Same first-draw positive-y contact disturbance for every matched setting."""
    for root, h, tasks, pairs, gate in movies:
        group, i, expert, goal = pushing_windows.contact_trial(root, seed)
        folders = {
            (t["B"], t.get("pulse_mm"), t["policy"]): root / t["id"]
            for t in tasks
            if t["seed"] == seed
        }
        for b, r in sorted(pairs):
            tracks = {"Expert": expert}
            for method in ("continued", *contrasts.ORDER):
                policy = contrasts.POLICIES[method]
                key = (0, None) if method == "continued" else (b, r)
                folder = folders[*key, policy]
                fallback = read_json(folder / "cohort.json")["fallback"]
                with np.load(folder / f"eval-{group}.npz", allow_pickle=False) as clip:
                    tracks[policy + (" (BC)" if fallback else "")] = clip["x"][i]
            logger.movie(f"contact-h{h}-b{b}-r{r}-s{seed}", tracks, goal=goal, dt=DT, gate=gate)


def _session(config, out, name, **metadata):
    group = pushing.tracking_group(config)
    info = dict(
        profile=config["profile"],
        seed=config["seeds"][0],
        cfg=config["paths_lock"]["protocol"],
        lock_id=config["paths_lock"]["checksum"],
        cells={name: {"kind": "report"}},
        run_name=f"{group}-{name}",
        **metadata,
    )
    (out / "metrics.jsonl").unlink(missing_ok=True)
    return telemetry.session(config["wandb"], "pushing", out, group, name, info)


def _primary(entry, tables):
    metric = entry["metric"]
    target = "delta_" + metric
    rates = {
        r["method"]: r[metric + "_pct"]
        for r in tables["summary"]
        if r["selected"] and r["grid"] == "heldout" and r["split"] == "controlled"
    }
    (row,) = (r for r in tables["deltas"] if r["primary"])
    fits = [r for r in tables["paired"] if r["primary"]]
    n = len(fits)
    if n != row["fits"] or n != 5 or row["trials_per_fit"] != selection.TRIALS:
        raise ValueError("Incomplete primary confirmation")
    diff = row[target + "_pp"]
    # Preserve the five-outcome family even if another outcome is unavailable.
    lo = hi = None
    if row["available"]:
        errors = [100 * r[target] for r in fits]
        width = t.ppf(1 - 0.025 / len(selection.NAMES), n - 1) * stdev(errors) / sqrt(n)
        lo, hi = diff - width, diff + width
    return dict(
        outcome=entry["outcome"],
        metric=metric,
        fits=n,
        trials_per_fit=selection.TRIALS,
        constrained_pct=rates["constrained"],
        shooting_pct=rates["shooting"],
        delta_pp=diff,
        lo=row[target + "_lo"],
        hi=row[target + "_hi"],
        family_lo=lo,
        family_hi=hi,
        fallbacks=row["fallbacks"],
        operational_delta_pp=row["operational_" + target + "_pp"],
    )


def outcome(root, config, task):
    out = root / task["id"]
    name = task["outcome"]
    entry = config["paths_lock"]["selections"][name]
    fields = (
        "grid",
        "seed",
        "H",
        "B",
        "pulse_mm",
        "method",
        "fallback",
        "group",
        "row",
        "handoff_step",
        "split",
        "phase",
        "draw",
        "dx",
        "dy",
        "success",
        "final_success",
    )
    if name == "passage":
        fields += (*paths.GATE_METRICS, *paths.PREFIX)
    with atomic(out / "trials.csv") as temp, temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        results, tables, movies = _collect(root, config, entry, writer)
    study = dict(selection=entry, seeds=config["seeds"])
    tables.update(contrasts.analyze(study, results))
    primary = _primary(entry, tables)
    write_json(out / "primary.json", primary)
    write_json(out / "selection.json", entry)
    for key, rows in tables.items():
        if key == "rejections" and not rows:
            write_text(
                out / "rejections.csv",
                "H,seed,pulse_mm,condition,B,method,reason,rejected,bounded_rejected\n",
            )
        else:
            write_csv(out / f"{key}.csv", rows)
    links = (
        "\n[Matched contact replays](motion.html) · [Trial events](trials.csv) · "
        "[Coverage and cost](coverage.csv) · [Shared IDs](overlap.csv) · "
        "[Rejections](rejections.csv) · [Training pulses](pulses.csv) · "
        "[Development selection](selection.json)\n"
    )
    write_text(out / "report.md", contrasts.text(study, tables) + links)
    with _session(config, out, name, winners=entry["winners"]) as logger:
        logger.metrics("primary", primary)
        for row in tables["summary"]:
            if row["split"] == "controlled" and (row["selected"] or row["B"] == 0):
                logger.metrics(f"{row['grid']}/h{row['H']}/{row['method']}", row)
        for row in tables["coverage"]:
            if row["condition"] == "pooled":
                prefix = f"teacher/h{row['H']}/b{row['B']}/r{row['pulse_mm']}/s{row['seed']}"
                logger.metrics(prefix + "/" + row["method"], row)
        _movies(logger, config["seeds"][0], movies)
        write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))


def overview(root, config, task):
    out = root / task["id"]
    record = config["paths_lock"]
    rows = []
    lines = [
        "# Planar pushing · exact dynamics · held-out policy success",
        "",
        f"Selection from five development runs, frozen in [this lock](lock.json) "
        f"(`{record['checksum']}`). Each method uses its own selected setting. "
        "Each rate averages five new fits, with 1,176 controlled trials per fit. "
        "The difference is constrained PATCH minus CCIL-MS in percentage points.",
        "",
        "| Outcome | Constrained PATCH % | CCIL-MS % | Difference | 95% interval | Family interval | BC fallbacks |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for name in selection.NAMES:
        row = read_json(root / "outcomes" / name / "primary.json")
        if row["outcome"] != name or row["metric"] != selection.metric(name):
            raise ValueError("Incorrect confirmation outcome")
        rows.append(row)
        link = f"[{name}](../outcomes/{name}/report.md)"
        values = [contrasts._show(row[k]) for k in ("constrained_pct", "shooting_pct", "delta_pp")]
        intervals = [
            "—" if row[p + "lo"] is None else f"[{row[p + 'lo']:+.2f}, {row[p + 'hi']:+.2f}]"
            for p in ("", "family_")
        ]
        lines.append("| " + " | ".join([link, *values, *intervals, str(row["fallbacks"])]) + " |")
    lines += [
        "",
        "Success requires the final pose. Passage also requires collision-free crossing. "
        "The original and passage comparisons share the same demonstration and can reuse "
        "H=32 fits. They are dependent outcomes. Each new motion has one demonstration.",
        "",
        "Student t intervals use paired fit differences. Family intervals use a Bonferroni "
        "adjustment across five outcomes (99% each). Both rely on the fit-level t approximation "
        "with only five seeds. A BC fallback makes the affected treatment estimate unavailable. "
        "Operational results including substitutions are in [primary.csv](primary.csv).",
        "",
        "[All development scores](development.csv) · Use the linked outcome reports for "
        "individual fits, matched controls, original-grid results and motion replays.",
        "",
    ]
    write_text(out / "report.md", "\n".join(lines))
    write_json(out / "lock.json", record)
    write_csv(out / "primary.csv", rows)
    write_csv(
        out / "development.csv",
        (
            dict(
                outcome=name,
                metric=entry["metric"],
                selected=all(row[k] == v for k, v in entry["winners"][row["method"]].items()),
                **row,
            )
            for name, entry in record["selections"].items()
            for row in entry["scores"]
        ),
    )
    with _session(config, out, "overview") as logger:
        for row in rows:
            logger.metrics(row["outcome"], row)
