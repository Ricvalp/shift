"""One join of immutable, verified result shards. No teacher or simulator calls."""

import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

from rechunk.io import digest, read_json, write_csv, write_json, write_text

from . import analysis as a
from . import design as d
from . import evaluate, history, store


def flat(row):
    return {k: v for k, v in row.items() if not isinstance(v, (dict, list))}


def index(r):
    return r["start"], r["horizon"], r["method"], r["restart"]


def _insert(table, key, value):
    if key in table:
        raise ValueError(f"Duplicate measurement {key}")
    table[key] = value


def evidence(root, valid, out, bank, meta):
    reach, windows, directions, refs, paths = {}, {}, {}, {}, defaultdict(dict)
    branches, witnesses, margins, controls, strips = [], [], [], {}, {}
    failures = []
    # Match the physical query, numerical tolerances and target exactly.
    # A witness under a smaller cap is also legal at every larger cap.
    bounds = {}

    def add_event(q, target, B, event, status, cap, source):
        if status not in ("witness", "excluded"):
            return
        key = (tuple(q), tuple(target), B, event)
        prev = bounds.setdefault(key, {})
        if status == "excluded":
            if "witness" in prev and prev["witness"][0] <= cap:
                failures.append(dict(key=key, witness=prev["witness"], exclusion=[cap, source]))
            if status not in prev or cap > prev[status][0]:
                prev[status] = [cap, source]
        else:
            if "excluded" in prev and prev["excluded"][0] >= cap:
                failures.append(dict(key=key, witness=[cap, source], exclusion=prev["excluded"]))
            if status not in prev or cap < prev[status][0]:
                prev[status] = [cap, source]

    pathrows = []
    assigned = Counter()
    for name, (task, _) in valid.items():
        stage = task["stage"]
        if stage not in ("oracle", "margin", "directions", "paths", *d.SOLVES):
            continue
        spec = task["spec"]
        tag = spec["tag"]
        for r in store.records(root / name):
            h = r["horizon"]
            key = (tag, r.get("start"), h)
            base = dict(cell=tag, shard=name)
            if r["kind"] in ("path", "oracle"):
                for event in a.EVENTS:
                    witness = r["result"]["witnesses"].get(event)
                    cap = witness["peak"] if witness is not None else spec["C"]
                    add_event(r["query"], r["target"], h, event, r["result"][event], cap, name)
            if r["kind"] == "window":
                diag = r["diagnostics"]
                wk = (tag, r["anchor"], h)
                win = dict(
                    **base,
                    **flat(r),
                    **flat(diag),
                    active=diag.get("active", []),
                    signs=diag.get("signs"),
                    near=diag.get("near"),
                    slack=diag.get("slack"),
                )
                if wk in windows:
                    if any(
                        windows[wk].get(k) != win.get(k)
                        for k in ("active", "saturated", "rho_lin", "time", "episode_id")
                    ):
                        raise ValueError(f"Inconsistent anchor diagnostics {wk}")
                else:
                    windows[wk] = win
                if r["reference"] is not None:
                    ref = r["reference"]
                    _insert(
                        refs,
                        wk,
                        dict(
                            **base,
                            anchor=r["anchor"],
                            horizon=h,
                            labels=r["labels"],
                            **flat(ref),
                            seconds_per_query=ref["seconds"] / r["labels"],
                            zero_check=ref.get("zero_check"),
                            trials=len(ref.get("proposals", [])),
                        ),
                    )
            elif r["kind"] == "proposal":
                for event, ok in _flags(r, meta, bank["epsilon"]).items():
                    if ok and "recorded" in r:
                        add_event(r["query"], r["recorded"], h, event, "witness", r["peak"], name)
                if r["method"] == "shared" and r["solver_ok"]:
                    assigned[tag, r["anchor"], h] += 1
            elif r["kind"] == "direction":
                active = bool(windows[tag, r["anchor"], h]["active"])
                _insert(directions, key, dict(**base, **flat(r), active=active))
            elif r["kind"] == "oracle":
                res = r["result"]
                if res.get("contradictions"):
                    failures.append(dict(**base, key=key, events=res["contradictions"]))
                row = {
                    **base,
                    **flat(r),
                    **flat(res),
                    "target": r["target"],
                    "query": r["query"],
                    "work": res["work"],
                }
                _insert(reach, key, row)
                if "strip" in r:
                    strips[key] = r["strip"]
                for b in res["branches"]:
                    branches.append({**base, "start": r["start"], "horizon": h, **flat(b)})
                for event, w in res["witnesses"].items():
                    witnesses.append(dict(**base, start=r["start"], horizon=h, event=event, **w))
            elif r["kind"] == "margin":
                res = r["result"]
                for trial in res["trials"]:
                    w = trial.get("witness")
                    cap = w["peak"] if w is not None else trial["cap"]
                    add_event(r["query"], r["target"], h, "equality", trial["status"], cap, name)
                for n in d.PHYSICAL:
                    cell = d.cell(n)
                    if cell.D == spec["D"]:
                        margins.append(
                            dict(
                                **base,
                                **flat(r),
                                **flat(res),
                                C=cell.C,
                                margin_lower=cell.C - res["upper"]
                                if res["upper"] is not None
                                else None,
                                margin_upper=cell.C - res["lower"]
                                if res["lower"] is not None
                                else None,
                            )
                        )
            elif r["kind"] == "path":
                res = r["result"]
                _insert(paths[(*key, r["method"])], r["location"], res["equality"])
                pathrows.append(
                    {**base, **flat(r), "target": r["target"], "query": r["query"], **flat(res)}
                )
                if res.get("contradictions"):
                    failures.append(dict(**base, key=key, events=res["contradictions"]))
    for wk, ref in refs.items():
        ref["assigned_labels"] = assigned[wk]
        ref["seconds_per_label"] = ref["total_seconds"] / assigned[wk] if assigned[wk] else None
    for label, rows in [
        ("oracle", reach.values()),
        ("windings", branches),
        ("witnesses", witnesses),
        ("margins", margins),
        ("paths", pathrows),
        ("windows", windows.values()),
        ("references", refs.values()),
        ("directions", directions.values()),
    ]:
        write_csv(out / (label + ".csv"), rows)
    diag = a.diagnostic_counts(
        windows.values(), a.groups(directions.values(), "cell", "horizon"), bank["tau"]
    )
    write_csv(out / "initial.csv", diag)
    counts = []
    for (cell, h, radius), rr in a.groups(reach.values(), "cell", "horizon", "radius").items():
        row = dict(
            cell=cell,
            horizon=h,
            radius=radius,
            attempts=len(rr),
            seconds=sum(r["seconds"] for r in rr),
            borderline=sum(r["borderline"] for r in rr),
            budget_limited=sum(r["budget_limited"] for r in rr),
        )
        for event in a.EVENTS:
            counts_event = Counter(r[event] for r in rr)
            for status in ("excluded", "unresolved", "unsupported", "witness"):
                row[event + "_" + status] = counts_event[status]
            row[event + "_lower"] = counts_event["witness"] / len(rr)
            row[event + "_upper"] = 1 - counts_event["excluded"] / len(rr)
        counts.append(row)
    write_csv(out / "reachability.csv", counts)
    for (cell, h), rr in a.groups(refs.values(), "cell", "horizon").items():
        count = sum(r["assigned_labels"] for r in rr)
        total = sum(r["total_seconds"] for r in rr)
        controls[cell, h] = dict(
            assigned_labels=count,
            total_seconds=total,
            total_seconds_per_label=total / count if count else None,
            total_seconds_per_query=total / sum(r["labels"] for r in rr),
            cell=cell,
            horizon=h,
            windows=len(rr),
            unavailable=sum(not r["ok"] for r in rr),
            unavailable_fraction=sum(not r["ok"] for r in rr) / len(rr),
            seconds=sum(r["seconds"] for r in rr),
            seconds_per_query=sum(r["seconds"] for r in rr) / sum(r["labels"] for r in rr),
        )
    write_csv(out / "reference-cost.csv", controls.values())
    return reach, windows, directions, paths, strips, failures


def _flags(r, meta, eta):
    return dict(
        equality=r.get("fixed_error", float("inf")) <= meta["equality_tol"],
        tolerance=r.get("end_error", float("inf")) <= eta,
        full=r["valid"] is True,
    )


def _collapse_proposal(r, task, win, util, reach, direction, path):
    spec = task["spec"]
    info = r["diagnostics"]
    row = {
        **flat(r),
        **{k: v for k, v in flat(util).items() if k != "kind"},
        **spec,
        "cell": spec["tag"],
        "shard": task["name"],
        "nominal_saturated": bool(win["saturated"]),
        "active": bool(win["active"]),
        "reserve": win.get("inward"),
        "rho_lin": win.get("rho_lin"),
        "blocked": direction.get("blocked"),
        "tangent_feasible": direction.get("feasible"),
        "branch": info.get("branch"),
        "final_path": path.get("final"),
        "intermediate": path.get("intermediate"),
    }
    for k in (
        "seconds",
        "derivative_calls",
        "model_calls",
        "accepted_steps",
        "rejected_steps",
        "entries",
        "releases",
        "repairs",
        "min_slack",
        "endpoint_error",
        "failed_s",
        "stationarity",
    ):
        row[k] = info.get(k)
    if row["repairs"] is None and "trace" in info:
        row["repairs"] = sum(t.get("repairs", 0) for t in info["trace"])
    row.update(recovered=bool(r["model_valid"] and r["valid"]))
    for event in a.EVENTS:
        row[event] = reach.get(event, "unresolved")
    row["failure_class"] = a.classify(row, reach, direction, path)
    return row


def join(root, meta, valid, bank, out, evidence_tables):
    reach, windows, directions, paths, strips, failures = evidence_tables
    attempts = []
    motion = {}
    combined = defaultdict(set)
    coverage = Counter()
    vectors = []
    columns = (
        "shard",
        "start",
        "horizon",
        "method",
        "restart",
        "reason",
        "solver_reason",
        "model_valid",
        "first",
        "valid",
        "model_miss",
        "fixed_error",
        "end_error",
        "refined_miss",
        "peak",
        "delta",
        "occupancy",
        "hold",
        "audit_error",
    )
    with gzip.open(out / "all-proposals.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        for name, (task, _) in valid.items():
            if task["stage"] not in d.SOLVES:
                continue
            spec = task["spec"]
            tag = spec["tag"]
            extras = {}
            utility = "utility/" + name
            if utility in valid:
                for r in store.records(root / utility):
                    _insert(extras, index(r), r)
            rows = defaultdict(list)
            for r in store.records(root / name):
                if r["kind"] != "proposal":
                    continue
                j, h, m, k = index(r)
                key = spec["physics"], j, h
                ref = reach.get(key, {})
                if ref and (
                    ref["query"] != r["query"]
                    or ("recorded" in r and ref["target"] != r["recorded"])
                ):
                    raise ValueError(f"Unmatched query or recorded target {key}")
                if (
                    r.get("peak", float("inf")) <= spec["C"]
                    and utility in valid
                    and index(r) not in extras
                ):
                    raise ValueError(f"Unmatched BC branch {name} {index(r)}")
                # A physically verified sequence witnesses the event even when
                # another model rejected it. Transfer across nested caps only
                # within the same D, query and physical target.
                writer.writerow(
                    dict(
                        r,
                        shard=name,
                        **{v: extras[index(r)][v] for v in ("delta", "occupancy", "hold")}
                        if index(r) in extras
                        else {},
                    )
                )
                if spec["gravity_offset"] and "physical_residual" in r:
                    vectors.append(
                        dict(
                            cell=tag,
                            start=j,
                            horizon=h,
                            method=m,
                            restart=k,
                            **{
                                v: r[v]
                                for v in (
                                    "D_err",
                                    "D_err_expert",
                                    "target_shift",
                                    "model_residual",
                                    "physical_residual",
                                    "identity_error",
                                    "recorded_offset",
                                    "representative_offset",
                                    "winding_change",
                                    "prediction_winding",
                                )
                            },
                        )
                    )
                for event, flag in _flags(r, meta, bank["epsilon"]).items():
                    if flag:
                        for cell in d.PHYSICAL:
                            limits = d.cell(cell)
                            if limits.D == spec["D"] and r["peak"] <= limits.C:
                                physical = cell, j, h
                                combined[physical].add(event)
                                if reach.get(physical, {}).get(event) == "excluded":
                                    failures.append(
                                        dict(
                                            shard=name,
                                            key=physical,
                                            event=event,
                                            method=m,
                                            restart=k,
                                            actions=r["actions"],
                                        )
                                    )
                rows[j, h, m].append(r)
            expected = {
                (j, h, m) for j in task["starts"] for h in task["horizons"] for m in task["methods"]
            }
            if set(rows) != expected:
                raise ValueError(f"Incomplete solver shard {name}")
            for (j, h, m), rr in rows.items():
                if len(rr) != (meta["cfg"]["restarts"] if m == "shooting" else 1):
                    raise ValueError(f"Incomplete restart set {name}")
                r = evaluate.choose(rr)
                if (
                    sum(t["first"] for t in rr) != int(r["model_valid"])
                    or r["first"] != r["model_valid"]
                ):
                    raise ValueError(f"Selection changed in {name}")
                key = spec["physics"], j, h
                diag = directions.get((tag, j, h), {})
                win = windows[tag, r["anchor"], h]
                row = _collapse_proposal(
                    r,
                    task,
                    win,
                    extras.get(index(r), {}),
                    reach.get(key, {}),
                    diag,
                    paths.get((tag, j, h, m), {}),
                )
                row.update(
                    covers_radius=row["rho_lin"] >= r["radius"] * bank["tau"]
                    if row["rho_lin"] is not None
                    else None,
                    one_step=reach.get((spec["physics"], j, 1), {}).get("one_step_status"),
                    useful=None,
                    raw_gain=None,
                    verified_gain=None,
                    any_restart=any(t["valid"] and t["model_valid"] for t in rr),
                    actions_sha256=digest(r.get("actions")),
                )
                if utility in valid:
                    row.update(
                        useful=bool(row["recovered"] and row["delta"] > 0),
                        raw_gain=row.get("delta", 0) if row["model_valid"] else 0,
                        verified_gain=row["delta"] if row["recovered"] else 0,
                    )
                if m == "shooting":
                    for field in ("seconds", "derivative_calls", "model_calls"):
                        row[field] = rr[0]["diagnostics"].get(field)
                coverage[tag, m, j, h] += 1
                if (tag, j, h) in strips or (
                    h == 64 and r["anchor"] == bank["focus"][0] and j == task["starts"][0]
                ):
                    motion[tag, j, h, m] = r
                attempts.append(row)
    if any(v != 1 for v in coverage.values()):
        raise ValueError("Duplicate attempt")
    for (cell, j, h), row in reach.items():
        for event in a.EVENTS:
            if row[event] == "witness":
                witness_cap = d.cell(cell)
                for other in d.PHYSICAL:
                    limits = d.cell(other)
                    if limits.D == witness_cap.D and limits.C >= witness_cap.C:
                        k = other, j, h
                        combined[k].add(event)
                        if reach.get(k, {}).get(event) == "excluded":
                            failures.append(dict(source=cell, key=k, event=event))
    for r in attempts:
        ev = combined[r["physics"], r["start"], r["horizon"]]
        for event in a.EVENTS:
            r["combined_" + event] = "witness" if event in ev else r[event]
    # Several detectors can identify the same contradiction. Keep their evidence.
    write_csv(out / "contradictions.csv", failures)
    if failures:
        raise ValueError(
            f"{len(failures)} conflicting physical outcomes. Inspect {out / 'contradictions.csv'}"
        )
    write_csv(out / "decomposition.csv", vectors)
    write_csv(out / "attempts.csv", attempts)
    return attempts, motion


def tables(rows, bank, out, logger):
    summary = []
    starts = []
    deployment = []
    for (name, m), rr in sorted(a.groups(rows, "cell", "method").items()):
        for unit, ss in a.partition(rr):
            entry = dict(cell=name, method=m, unit=unit, **a.summary(ss))
            if unit in ("any", "multi"):
                known = {r["start"] for r in rr if r["one_step"] is not None}
                excluded = {r["start"] for r in rr if r["one_step"] == "infeasible"}
                expanded = {
                    r["start"] for r in rr if r["horizon"] > 1 and r["recovered"]
                } & excluded
                entry.update(
                    one_step_checked=len(known),
                    one_step_infeasible=len(excluded) if known else None,
                    expanded_starts=len(expanded) if len(known) == len(ss) else None,
                )
            summary.append(entry)
            if unit in ("any", "multi"):
                starts.extend(dict(r, unit=unit) for r in ss)
            if unit == "any":
                logger.metrics(f"any/{name}/{m}", entry)
                deployment.extend(ss)
    for r in summary:
        if r["unit"] in ("joint", "multi", "any"):
            continue
        if r["cell"] in d.PRIMARY:
            logger.metrics(
                f"h{r['unit']}/{r['cell']}/{r['method']}",
                {
                    k: r[k]
                    for k in (
                        "rate",
                        "attempts",
                        "useful_rate",
                        "witness_n",
                        "model_valid",
                        "unavailable",
                        "handoff_error_mean",
                        "end_error_mean",
                        "verified_gain_mean",
                    )
                },
            )
    write_csv(out / "coverage.csv", summary)
    write_csv(out / "starts.csv", starts)
    write_csv(out / "by-episode.csv", a.by(deployment, "cell", "method", "episode_id"))
    write_csv(out / "by-anchor.csv", a.by(deployment, "cell", "method", "anchor"))
    write_csv(out / "by-radius.csv", a.by(rows, "cell", "method", "horizon", "radius"))
    write_csv(
        out / "strata.csv",
        a.by(
            rows,
            "cell",
            "method",
            "horizon",
            "phase",
            "nominal_saturated",
            "reserve",
            "covers_radius",
        ),
    )
    write_csv(
        out / "crossover.csv",
        [
            r
            for r in summary
            if r["cell"] in d.PRIMARY[:2] + d.CROSS and r["method"] in ("lift", "direct")
        ],
    )
    write_csv(out / "paired.csv", a.compare(rows))
    fail = Counter(
        (
            r["cell"],
            r["method"],
            r["horizon"],
            r["branch"],
            r["reason"],
            r["failure_class"],
            r["full"],
            r["equality"],
        )
        for r in rows
    )
    write_csv(
        out / "failures.csv",
        (
            dict(
                cell=c,
                method=m,
                horizon=h,
                branch=b,
                reason=k,
                outcome=v,
                full=full,
                equality=eq,
                attempts=n,
            )
            for (c, m, h, b, k, v, full, eq), n in fail.items()
        ),
    )
    focus = [
        r
        for r in rows
        if r["method"] in ("direct", "shared", "lift", "constrained")
        and r["D"] in (2.5, 3.0)
        and r["C"] == r["S"] == 3
        and r["horizon"] in d.FOCUS
        and r["anchor"] in bank["focus"]
    ]
    mismatch = []
    for (D, g, protocol, m, h), rr in a.groups(
        focus, "D", "gravity_offset", "protocol", "method", "horizon"
    ).items():
        mismatch.append(
            dict(
                D=D,
                gravity_offset=g,
                protocol=protocol if g else "common",
                method=m,
                horizon=h,
                **a.summary(rr),
            )
        )
    write_csv(out / "mismatch.csv", mismatch)
    return summary


def reproduction(meta, rows, out, records):
    if not meta["source"]:
        return "Reconstruction or independent seed. No historical match claimed."
    h, (original, comparison) = records
    write_json(out / "history.json", h)
    if (
        h.get("original", {}).get("bank")
        != read_json(out.parents[1] / "prepare/inputs.json")["bank"]
    ):
        return "Original bank unavailable or changed. Historical match unknown."
    results = []
    studies = {"d3c3s3": original}
    if (
        "comparison" in h
        and h["paired"]["same_bank"]
        and h["paired"]["same_policy"]
        and all(h["paired"]["array_equality"].values())
        and h["comparison"]["limits"] == dict(D=3, C=4, S=3, P=3)
    ):
        studies["d3c4s3"] = comparison
    for r in rows:
        if r["cell"] not in studies or r["method"] not in ("lift", "direct"):
            continue
        ref = studies[r["cell"]][3].get((history.key(r), r["horizon"], r["method"]))
        if ref is None:
            continue
        results.append(
            dict(
                cell=r["cell"],
                start=r["start"],
                horizon=r["horizon"],
                method=r["method"],
                recovery_match=r["recovered"] == ref["recovered"],
                reason_match=r["reason"] == ref["reason"],
                actions_match=r["actions_sha256"] == ref["actions"],
                delta_match=r["delta"] == ref["delta"]
                if meta["P"] == 3 and "delta" in r and ref["delta"] is not None
                else None,
            )
        )
    write_csv(out / "reproduction.csv", results)
    if not results:
        return "No historical solver pairs in this snapshot."
    n = len(results)
    return f"Historical comparison over {n} matched attempts. Recovery changes {sum(not r['recovery_match'] for r in results)}, reason changes {sum(not r['reason_match'] for r in results)}, action array changes {sum(not r['actions_match'] for r in results)}. See history.json for missing inputs."


def inventory(meta, bank, valid):
    """Distinguish a missing shard from a solver rejection or unavailable law."""
    from argparse import Namespace

    from .runner import jobs

    requested = Namespace(cells=None, expanded=True, anchors=None, shard=(0, 1))
    for stage in ("directions", "oracle", "margin", *d.SOLVES):
        tasks = defaultdict(list)
        for task in jobs(meta, stage, bank, requested):
            tasks[task["spec"]["tag"]].append(task)
        for tag, group in tasks.items():
            present = [t for t in group if t["name"] in valid]

            def size(tasks):
                return sum(len(t["starts"]) * len(t["horizons"]) for t in tasks)

            yield dict(
                stage=stage,
                cell=tag,
                anchors=len(present),
                expected_anchors=len(group),
                missing=[t["anchor"] for t in group if t["name"] not in valid],
                pairs=size(present),
                expected_pairs=size(group),
                optional_expansion=stage == "methods" and tag not in d.PRIMARY,
                utility_shards=sum("utility/" + t["name"] in valid for t in present)
                if stage in d.SOLVES
                else None,
                path_shards=sum("paths/" + t["name"] in valid for t in present)
                if stage in d.SOLVES
                else None,
            )


def report(root, meta, valid, ignored, out, logger, args, records=None):
    scale = [root / n for n, (task, rec) in valid.items() if task["stage"] == "scaling"]
    lines = [
        "# Pendulum boundary study",
        "",
        f"Profile {meta['profile']}, data seed {meta['cfg']['data_seed']}, P = {meta['P']:g}.",
        f"Verified {len(valid)} shards. Ignored {len(ignored)} incomplete or unverified shards. See snapshot.json.",
        "All denominators below cover the verified snapshot only. Check completion before comparing conditions.",
        "",
    ]
    if scale:
        from . import scaling

        scaling.report(scale, out, paper=args.paper, figures=not args.no_figures)
        lines.append("See scaling.md for the separate local coefficient study.")
    if "prepare" in valid:
        bank = read_json(root / "prepare/bank.json")
        table = list(inventory(meta, bank, valid))
        write_csv(out / "inventory.csv", table)
        partial = [r for r in table if 0 < r["anchors"] < r["expected_anchors"]]
        lines.append(
            f"Partially completed cell/stage combinations {len(partial)}. See inventory.csv for unrun and missing anchors."
        )
        tables_in = evidence(root, valid, out, bank, meta)
        rows, motion = join(root, meta, valid, bank, out, tables_in)
        summaries = tables(rows, bank, out, logger)
        write_csv(out / "matrix.csv", meta["matrix"])
        lines.extend(
            [
                reproduction(meta, rows, out, records),
                "",
                f"Master bank `{bank['bank_id']}`. Expected {len(d.cohort(meta, bank))} starts for each unrestricted cell.",
                "Independent oracle classifications are numerical. Combined bounds also use saved physical witnesses.",
                "Recovery is retrospective over horizons. Deployment uses the first model-valid horizon. Utility requires BC.",
                "Paired intervals resample complete observed episodes and are exploratory. Check paired.csv and by-episode.csv.",
                "The D comparison changes trajectories and the BC fit. C may also cap P on both branches.",
                "",
                "| Cell | Method | Starts | Recovered | Useful | Deploy verified |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for r in summaries:
            if r["unit"] == "any":
                lines.append(
                    f"| {r['cell']} | {r['method']} | {r['attempts']} | {r['recovered']} | {r['useful'] if r['useful'] is not None else '—'} | {r['deploy_verified']} |"
                )
        if not args.no_figures:
            from . import figures

            figures.draw(root, out, rows, bank, tables_in[4], motion, logger, args.paper)
    if not args.no_figures:
        for path in out.glob("*.png"):
            logger.figure(path.stem, path)
    write_text(out / "report.md", "\n".join(lines) + "\n")
    write_text(out / "dictionary.md", Path(__file__).with_name("dictionary.md").read_text())
