"""Model-only selection, physical recovery and paired contrasts on a fixed denominator."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from rechunk.io import read_json, sha256, write_csv, write_json, write_text

from .design import PRIMARY, TARGETS, methods


def _validate(rows, bank, cfg, solvers):
    expected = {
        (s["start"], p, m, h)
        for s in bank["starts"]
        for p in TARGETS
        for m in solvers
        for h in cfg["horizons"]
    }
    for r in rows:
        key = r["start"], r["target"], r["method"], r["horizon"]
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate solver decision {key}")
        expected.remove(key)
        s = bank["starts"][r["start"]]
        if any(s[k] != r[k] for k in ("anchor", "episode_id", "time", "radius")):
            raise ValueError(f"Wrong trial metadata {key}")
        attempts = r["attempts"]
        n = cfg["restarts"] if r["method"] == "shooting" else 1
        if [a["restart"] for a in attempts] != list(range(n)) or any(
            type(a["model_valid"]) is not bool for a in attempts
        ):
            raise ValueError(f"Incomplete or unordered restarts {key}")
        for a in attempts:
            if "model_miss" in a:
                passed = (
                    a["model_miss"] <= bank["epsilon"] and a["model_max_speed"] <= bank["envelope"]
                )
                if passed != a["model_valid"] or a["model_miss"] != a[r["target"] + "_miss"]:
                    raise ValueError(f"Wrong model gate or target {key}")
            elif a["model_valid"]:
                raise ValueError(f"Missing prediction for accepted proposal {key}")
        first = next((a["restart"] for a in attempts if a["model_valid"]), None)
        if r["restart"] != first or r["accepted"] is not (first is not None):
            raise ValueError(f"Not the first model-valid restart {key}")
        if first is None:
            if r["valid"] is not None:
                raise ValueError(f"Spurious audit {key}")
        elif r["valid"] is None:
            if not r.get("audit_error"):
                raise ValueError(f"Unexplained missing audit {key}")
        elif r["valid"] is not (
            r["envelope_ok"] and max(r["end_error"], r["refined_miss"]) <= bank["epsilon"]
        ):
            raise ValueError(f"Inconsistent audit {key}")
        if first is not None and r["model_miss"] != attempts[first]["model_miss"]:
            raise ValueError(f"Wrong accepted residual {key}")
    if expected:
        raise ValueError(f"Missing solver decision {min(expected)}")


def _outcomes(rows, scope):
    grouped = defaultdict(list)
    for r in rows:
        if scope in ("any", "first") or r["horizon"] == scope:
            grouped[r["start"]].append(r)
    accepted, verified, missing = [], [], []
    for i, group in sorted(grouped.items()):
        selected = sorted((r for r in group if r["accepted"]), key=lambda r: r["horizon"])
        if scope == "first":
            selected = selected[:1]
        if selected:
            accepted.append(i)
            if any(r["valid"] is True for r in selected):
                verified.append(i)
            elif any(r["valid"] is None for r in selected):
                missing.append(i)
    return dict(
        starts=len(grouped), accept_ids=accepted, success_ids=verified, unresolved_ids=missing
    )


def _aggregate(rows, cfg):
    for scope in [*cfg["horizons"], "first", "any"]:
        sets = _outcomes(rows, scope)
        n = sets["starts"]
        accepted, recovered, missing = (
            len(sets[k]) for k in ("accept_ids", "success_ids", "unresolved_ids")
        )
        summary = dict(
            target=rows[0]["target"],
            method=rows[0]["method"],
            scope=str(scope),
            accepted=accepted,
            recovered=recovered,
            audit_missing=missing,
            failed_replay=accepted - recovered - missing,
            recovered_pct=100 * recovered / n,
            verified_per_accepted=recovered / accepted if accepted else None,
            **sets,
        )
        if type(scope) is int:
            trials = [r for r in rows if r["horizon"] == scope]
            summary.update(
                solver_failed=sum(r["solver_reason"] != "ok" for r in trials),
                strict_accepted=sum(
                    r["accepted"] and r["model_miss"] <= cfg["solver"]["endpoint_tol"]
                    for r in trials
                ),
                restart0_accepted=sum(r["restart"] == 0 for r in trials),
                restart0_recovered=sum(r["restart"] == 0 and bool(r["valid"]) for r in trials),
            )
            for field in ("model_calls", "derivative_calls", "seconds"):
                summary[field] = sum(r[field] for r in trials)
            for field in (
                "model_miss",
                "recorded_miss",
                "replay_miss",
                "end_error",
                "end_prediction_error",
                "end_benefit",
                "handoff_benefit",
                "command_change",
            ):
                values = [r[field] for r in trials if r["accepted"] and r.get(field) is not None]
                summary[field + "_median"] = median(values) if values else None
                summary[field + "_n"] = len(values)
        yield summary


def _replication(rows, frozen):
    """Check that the newly executed recorded-target arm matches archived decisions."""
    path = Path(frozen["path"]) / "attempts.csv"
    if sha256(path) != frozen["attempts"]:
        raise ValueError("Archived control changed")
    keys = {(r["start"], r["horizon"], r["method"]): r for r in rows if r["target"] == "recorded"}
    previous = {k: (None, None) for k in keys}
    seen = set()
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            k = int(r["start"]), int(r["horizon"]), r["method"]
            if k not in keys:
                continue
            seen.add(k)
            if r["first"] == "True":
                if previous[k][0] is not None:
                    raise ValueError(f"Two recorded choices in the archive {k}")
                previous[k] = (
                    int(r["restart"]),
                    {"True": True, "False": False, "": None}[r["valid"]],
                )
    if seen != keys.keys():
        raise ValueError("Missing recorded controls")
    return [
        dict(
            start=k[0],
            horizon=k[1],
            method=k[2],
            archived_restart=previous[k][0],
            archived_valid=previous[k][1],
            restart=r["restart"],
            valid=r["valid"],
        )
        for k, r in keys.items()
        if previous[k] != (r["restart"], r["valid"])
    ]


def _movies(out, rows, bank, data, model, logger):
    from rechunk.recovery import pendulum as plant
    from rechunk.recovery.gallery import write_gallery
    from rechunk.recovery.transport import dynamics
    import numpy as np

    truth = dynamics(plant)
    starts = bank["starts"]
    chosen = []
    # The first model-accepted ID, never the best after physical replay.
    for target in TARGETS:
        for method in ("shooting", "constrained", "tube"):
            candidates = [
                r
                for r in rows
                if r["method"] == method
                and r["target"] == target
                and r["horizon"] == PRIMARY
                and r["accepted"]
            ]
            if candidates:
                chosen.append(min(candidates, key=lambda r: r["start"]))
    if not chosen:
        # Even if the solver returns no usable commands, show the model's
        # response to the archived expert actions at the first perturbation.
        chosen = [None]
    clips = []
    for r in chosen:
        j = 0 if r is None else r["start"]
        start = starts[j]
        i, t = start["episode"], start["time"]
        q = np.asarray(start["query"])
        x = data["x"][i, t : t + PRIMARY + 1]
        u = data["u"][i, t : t + PRIMARY]
        v = u if r is None else np.asarray(r["attempts"][r["restart"]]["actions"])
        name = "unchanged" if r is None else f"{r['target']}-{r['method']}"
        name += f"-s{j}-h{PRIMARY}"
        tracks = dict(Expert=x)
        if r is not None:
            tracks["Unchanged"] = truth.path(q, u)
        tracks.update(Predicted=model.path(q, v), Realized=truth.path(q, v))
        logger.movie(name, tracks, comparison=("Predicted", "Realized"), dt=plant.DT)
        clips.append(dict(name=name, start=j, verified=None if r is None else r["valid"]))
    write_json(out / "clips.json", clips)
    write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))


def _public(r):
    return {k: v for k, v in r.items() if not k.endswith("_ids")}


def _recognition(out, cell, count):
    """Read A only after every B choice is sealed. Never feed an oracle command to B."""
    parent = "fit-" + cell["activation"] if cell["stage"] == "b2" else "a-" + cell["kind"]
    path = out.parent / parent
    if read_json(path / "frozen.json") != read_json(out / "frozen.json"):
        raise ValueError("A and B refer to different weights or starts")
    with (path / "recognition.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count or len({r["start"] for r in rows}) != count:
        raise ValueError("Incomplete A recognition table")
    return {
        p: {int(r["start"]): {"True": True, "False": False}[r["recognized_" + p]] for r in rows}
        for p in TARGETS
    }


def _joint(subset, recognized):
    """Cross-tabulate recognition of an existing label and generation of a new one."""
    chosen = {r["start"]: r for r in subset if r["horizon"] == PRIMARY}
    for flag in (True, False):
        rows = [chosen[i] for i, ok in recognized.items() if ok == flag]
        yield dict(
            target=subset[0]["target"],
            method=subset[0]["method"],
            recognized=flag,
            starts=len(rows),
            solver_failed=sum(r["solver_reason"] != "ok" for r in rows),
            rejected=sum(not r["accepted"] for r in rows),
            audit_missing=sum(r["accepted"] and r["valid"] is None for r in rows),
            failed_replay=sum(r["valid"] is False for r in rows),
            recovered=sum(r["valid"] is True for r in rows),
        )


def save(rows, out, logger, bank, data, model, info):
    cell = info["cells"][info["cell"]]
    _validate(rows, bank, info["cfg"], methods(cell))
    recognized = _recognition(out, cell, info["comparison"]["exact_successes"])
    coverage, failures, joint = [], [], []
    for target in TARGETS:
        for method in methods(cell):
            subset = [r for r in rows if (r["target"], r["method"]) == (target, method)]
            for counts in _joint(subset, recognized[target]):
                joint.append(counts)
                label = "recognized" if counts["recognized"] else "unrecognized"
                logger.metrics(f"joint/{target}/{method}/{label}", counts)
            for summary in _aggregate(subset, info["cfg"]):
                coverage.append(summary)
                logger.metrics(f"{target}/{method}/{summary['scope']}", _public(summary))
            counts = Counter(
                (
                    r["horizon"],
                    r.get("audit_error")
                    or ("physical_miss" if r["valid"] is False else r["reason"]),
                )
                for r in subset
                if r["valid"] is not True
            )
            failures.extend(
                dict(target=target, method=method, horizon=h, reason=reason, count=count)
                for (h, reason), count in sorted(counts.items())
            )
    write_csv(out / "failures.csv", failures)
    write_csv(out / "joint.csv", joint)
    write_csv(out / "coverage.csv", map(_public, coverage))
    write_csv(
        out / "decisions.csv", ({k: v for k, v in r.items() if k != "attempts"} for r in rows)
    )
    write_csv(
        out / "attempts.csv",
        (
            dict(
                start=r["start"],
                horizon=r["horizon"],
                target=r["target"],
                method=r["method"],
                selected=a["restart"] == r["restart"],
                **{k: v for k, v in a.items() if k != "actions"},
            )
            for r in rows
            for a in r["attempts"]
        ),
    )
    replication = None
    if cell["stage"] == "b1":
        changed = _replication(rows, info["models"][cell["kind"]])
        replication = len(changed)
        write_json(out / "replication_differences.json", changed)
        logger.metrics("replication", dict(differences=replication))
        if changed:
            print(f"WARNING: {len(changed)} recorded decisions differ from archive", flush=True)
    _log_pairs(info, out, logger, coverage)
    _movies(out, rows, bank, data, model, logger)
    return dict(coverage=coverage, replication_differences=replication, joint=joint)


def contrast(left, right):
    """Paired counts for identical starts. Missing audits contribute no verified success."""
    if left["starts"] != right["starts"] or left["scope"] != right["scope"]:
        raise ValueError("Incompatible paired cohorts")
    result = dict(starts=left["starts"], scope=left["scope"])
    for key, label in (("accept_ids", "accepted"), ("success_ids", "recovered")):
        a, b = set(left[key]), set(right[key])
        result.update(
            {
                label + "_both": len(a & b),
                label + "_left_only": len(a - b),
                label + "_right_only": len(b - a),
                label + "_neither": left["starts"] - len(a | b),
                label + "_delta_pp": 100 * (len(b) - len(a)) / left["starts"],
            }
        )
    result["unresolved_either"] = len(set(left["unresolved_ids"]) | set(right["unresolved_ids"]))
    return result


def _pairs(table, graph, only=None):
    for (name, target, m, scope), right in table.items():
        if only is not None and name != only:
            continue
        cell = graph[name]
        references = []
        if target == "replay":
            references.append(("target", name, "recorded", m))
        if m not in ("unchanged", "shooting", "tube"):
            references.append(("shooting", name, target, "shooting"))
        if cell["stage"] == "b2":
            references.append(("activation", "b1-standard", target, m))
        if cell["stage"] == "b3":
            references.append(("endpoint", "b1-" + cell["kind"], target, "constrained"))
            references.append(("shooting", "b1-" + cell["kind"], target, "shooting"))
        for axis, ref, protocol, baseline in references:
            left = table[ref, protocol, baseline, scope]
            yield dict(
                axis=axis,
                left=ref,
                left_target=protocol,
                left_method=baseline,
                right=name,
                right_target=target,
                right_method=m,
                **contrast(left, right),
            )


def _log_pairs(info, out, logger, coverage):
    """Mirror the primary paired contrasts while the current W&B session is open."""
    graph, name = info["cells"], info["cell"]
    sources = {name: coverage}
    for parent in graph[name]["needs"]:
        if not graph[parent]["analysis"]:
            sources[parent] = read_json(out.parent / parent / "summary.json")["coverage"]
    table = {
        (n, r["target"], r["method"], r["scope"]): r
        for n, rows in sources.items()
        for r in rows
        if r["scope"] == str(PRIMARY)
    }
    for pair in _pairs(table, graph, only=name):
        prefix = f"paired/{pair['axis']}/{pair['right_target']}/{pair['right_method']}"
        logger.metrics(prefix, pair)


def _fmt(value):
    return "—" if value is None else f"{value:.4g}"


def collect(root, meta, completed):
    """Rebuild cross-cell tables exclusively from verified receipts."""
    graph = meta["cells"]
    diagnostics, table, differences, joint = [], {}, {}, []
    for name in graph:
        if name not in completed:
            continue
        summary = read_json(root / name / "summary.json")
        if graph[name]["analysis"]:
            diagnostics.append(dict(cell=name, **summary))
            continue
        if summary["replication_differences"] is not None:
            differences[name] = summary["replication_differences"]
        joint.extend(dict(cell=name, **row) for row in summary["joint"])
        for r in summary["coverage"]:
            table[name, r["target"], r["method"], r["scope"]] = r
    lines = [
        "# Pendulum model and solver diagnostics",
        "",
        f"Profile **{meta['profile']}**. All comparisons share {meta['comparison']['starts']} "
        "perturbations from eight training demonstrations and one fit seed. "
        "The velocity and torque limits stay fixed. All physical audits use the recorded endpoint.",
        "",
        f"Completed {len(completed)} of {len(graph)} cells in the full A/B design. "
        "A staged run can be complete for the selected stages only.",
        "",
    ]
    if differences:
        lines += [
            "Recorded-target decisions differing from the original archive (restart or physical audit) "
            + ", ".join(f"{n} **{count}**" for n, count in differences.items())
            + ".",
            "",
        ]
        if any(differences.values()):
            lines += [
                "**Check replication_differences.json before interpreting any comparisons.**",
                "",
            ]
    if diagnostics:
        write_csv(root / "diagnostics.csv", diagnostics)
        lines += [
            "## A · Fixed commands and B2 activation controls",
            "",
            "Mean scaled error at step 64. Unchanged and corrected errors use the same verified "
            "correction subset. Recognition counts physically successful labels passing each model gate.",
            "",
            "| Model | Expert | Unchanged | Corrected | Action Jacobian rel. | Direction rel. "
            "| Finite effect rel. | Recorded | Replay |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for d in diagnostics:
            values = " | ".join(
                _fmt(d[k])
                for k in (
                    "expert_error",
                    "paired_perturbed_error",
                    "corrected_error",
                    "corrected_action_jac_relative",
                    "directional_relative",
                    "finite_relative",
                )
            )
            lines.append(
                f"| [{d['cell']}]({d['cell']}/diagnostics.md) | {values} | "
                f"{d['recognized_recorded']}/{d['corrected']} | "
                f"{d['recognized_replay']}/{d['corrected']} |"
            )
        lines.append("")
    if table:
        write_csv(root / "joint.csv", joint)
        lines += [
            "See [joint.csv](joint.csv) for solver outcomes split by whether the model "
            "recognized the archived, physically successful label on that start. "
            "Recognition certifies the model gate for that label. A strict equality solver "
            "may still have no exact solution.",
            "",
        ]
        paired = list(_pairs(table, graph))
        write_csv(
            root / "coverage.csv", (dict(cell=n, **_public(r)) for (n, _, _, _), r in table.items())
        )
        write_csv(root / "paired.csv", paired)
        lines += [
            "## B · Physical recovery",
            "",
            "B=64 is primary. First commits to the shortest model-accepted horizon. Any counts "
            "retrospective success at one or more horizons. Each horizon uses the first accepted "
            "restart. Shooting has eight restarts. Other methods have one. Missing audits count "
            "as unverified. Costs and zero-initialization shooting are in [coverage.csv](coverage.csv).",
            "",
            "| Cell | Target | Solver | Accepted at 64 | Verified at 64 | Missing at 64 "
            "| First | Any |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for (n, t, m, h), r in table.items():
            if h == str(PRIMARY):
                lines.append(
                    f"| [{n}]({n}/motion.html) | {t} | {m} | {r['accepted']} | "
                    f"{r['recovered']} | {r['audit_missing']} | "
                    f"{table[n, t, m, 'first']['recovered']} | {table[n, t, m, 'any']['recovered']} |"
                )
        lines += [
            "",
            "## Paired changes at B=64",
            "",
            "The change in verified recovery is right minus left in percentage points. "
            "Full paired counts, including acceptance and shooting comparisons, are in "
            "[paired.csv](paired.csv).",
            "",
            "| Comparison | Left | Right | Both | Left only | Right only | Change (pp) |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for p in paired:
            if p["scope"] == str(PRIMARY) and p["axis"] != "shooting":
                lines.append(
                    f"| {p['axis']} | {p['left']} {p['left_target']} {p['left_method']} | "
                    f"{p['right']} {p['right_target']} {p['right_method']} | "
                    f"{p['recovered_both']} | {p['recovered_left_only']} | "
                    f"{p['recovered_right_only']} | {p['recovered_delta_pp']:+.2f} |"
                )
    write_text(root / "report.md", "\n".join(lines) + "\n")
    write_json(
        root / "progress.json",
        dict(completed=completed, pending=[n for n in graph if n not in completed]),
    )
