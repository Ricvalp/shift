"""Validation and aggregation of previously saved artifacts only."""

import numpy as np
from ..artifacts import receipt, statuses, transaction
from ..design import STAGES
from ..io import code_id, digest, read_json, seed, versions, write_csv, write_json, write_text
from .statistics import balanced, bootstrap, interval

METRICS = (
    "recovery",
    "task_success",
    "conditional",
    "peak",
    "recovery_s",
    "native_success",
    "matched_drift_px",
)


def number(x):
    return float(x) if np.isfinite(x) else None


def load(m, root):
    cfg = m["cfg"]
    s, r = len(cfg["seeds"]), len(m["refs"])
    grid = cfg["grid"]
    dims = {
        "nominal": (1, 1),
        "natural": (len(cfg["phases"]), 1),
        "controlled": (len(cfg["phases"]), len(grid) ** 2),
    }
    arms, counts, extras, arrays = None, [], [], {}
    zero_yield = set()
    for task in m["rows"]["post"]:
        table = read_json(root / task["id"] / "arms.json")
        if arms is None:
            arms = sorted(table)
        if sorted(table) != arms:
            raise ValueError("Arm roster changed across cells")
        for arm, a in table.items():
            if a["fallback"]:
                zero_yield.add(arm)
            counts.append(
                dict(
                    seed=task["seed"],
                    ref=task["ref"],
                    arm=arm,
                    **{k: v for k, v in a.items() if k not in ("ids", "exposure", "sources")},
                )
            )
    for kind, (p, g) in dims.items():
        arrays[kind] = {k: np.full((s, r, p, g, cfg["draws"], len(arms)), np.nan) for k in METRICS}
    seen = set()
    for t in m["rows"]["eval"]:
        ref = t["ref"]
        run = read_json(root / t["id"] / "evaluation.json")
        schedule = m["evaluation"][str(ref)][slice(*t["span"])]
        if sorted(run["aliases"]) != arms:
            raise ValueError("Evaluation missing an arm")
        for c, expected in zip(run["cases"], schedule, strict=True):
            cid = c["id"]
            if {k: v for k, v in c.items() if k != "id"} != expected or cid in seen:
                raise ValueError("Unexpected or duplicate rollout")
            seen.add(cid)
            kind = c["kind"]
            phase = 0 if kind == "nominal" else cfg["phases"].index(c["phase"])
            cell = (
                0
                if kind != "controlled"
                else grid.index(c["offset"][1]) * len(grid) + grid.index(c["offset"][0])
            )
            i = (cfg["seeds"].index(t["seed"]), m["refs"].index(ref), phase, cell, c["draw"])
            info = run["starts"][cid]
            outcomes = [run["results"][run["aliases"][arm]][cid] for arm in arms]
            if any(row["outcome"] != info["outcome"] for row in outcomes):
                raise ValueError("Handoff outcomes differ across policies")
            extras.append(
                dict(
                    seed=t["seed"],
                    ref=ref,
                    **c,
                    outcome=info["outcome"],
                    saturated=bool(np.any(info.get("saturated", []))),
                    position_px=info.get("position_error_px"),
                    velocity_px_s=info.get("velocity_error_px_s"),
                )
            )
            for k in METRICS:
                arrays[kind][k][i] = [row.get(k) for row in outcomes]
    if len(seen) != sum(map(len, m["evaluation"].values())) * s:
        raise ValueError("Missing scheduled rollout")
    return arrays, arms, counts, extras, zero_yield


def contrasts(arms):
    pairs = set()
    for name in arms:
        if name != "base":
            pairs.add((name, "base"))
        if name not in ("base", "bc"):
            pairs.add((name, "bc"))
        if name.endswith(".lift"):
            stem = name[:-4]
            pairs.update(
                (name, control)
                for control in (
                    stem + "direct",
                    stem + "copied",
                    stem + "dup_lift",
                    stem + "ccil" if stem + "ccil" in arms else "ccil",
                )
            )
        if name.endswith(".count.ccil"):
            pairs.add((name, name[:-4] + "dup_ccil"))
        if name.endswith(".direct"):
            stem = name[:-6]
            pairs.add((name, stem + ("dup_direct" if stem + "dup_direct" in arms else "dup_lift")))
    pairs.add(("ccil", "dup_ccil"))
    return sorted(pairs)


def metrics(c, arrays, arms, zero_yield, full):
    summary, paired, groups, cells = [], [], [], []
    grid = c["grid"]
    center = grid.index(0) * (len(grid) + 1)
    for kind, data in arrays.items():
        primary = data["recovery"]
        for name, x in [(kind, primary)] + (
            [("zero", primary[:, :, :, center : center + 1])] if kind == "controlled" else []
        ):
            valid = np.isfinite(x[..., 0])
            estimates = balanced(x)
            supported = bool(valid.any(axis=(2, 3, 4)).all())
            reps = None
            if full and min(x.shape[:2]) > 1 and supported:
                reps = bootstrap(x, c["bootstrap"], seed("paired-bootstrap", name))
            meta = dict(
                kind=name,
                n_seeds=x.shape[0],
                n_refs=x.shape[1],
                scheduled=valid.size,
                observed=int(valid.sum()),
                effective_seeds=int(valid.any(axis=(1, 2, 3, 4)).sum()),
                effective_refs=int(valid.any(axis=(0, 2, 3, 4)).sum()),
                missing=int((~valid).sum()),
                resamples=0 if reps is None else len(reps),
                available_all_refs=supported,
            )
            others = {
                k: balanced(y[:, :, :, center : center + 1] if name == "zero" else y)
                for k, y in data.items()
                if k != "recovery"
            }
            for i, arm in enumerate(arms):
                row = {k: number(v[i]) for k, v in others.items()}
                summary.append(
                    dict(
                        meta,
                        arm=arm,
                        recovery=number(estimates[i]),
                        any_fallback=arm in zero_yield,
                        **row,
                        **interval(reps[:, i] if reps is not None else None),
                    )
                )
            for a, b in contrasts(arms):
                i, j = arms.index(a), arms.index(b)
                unavailable = any(".paired." in k and k in zero_yield for k in (a, b))
                paired.append(
                    dict(
                        meta,
                        arm=a,
                        control=b,
                        contrast_available=not unavailable and supported,
                        fallback_included=a in zero_yield or b in zero_yield,
                        difference=None if unavailable else number(estimates[i] - estimates[j]),
                        **interval(
                            reps[:, i] - reps[:, j]
                            if reps is not None and not unavailable
                            else None
                        ),
                    )
                )
        phases = ["reset"] if kind == "nominal" else c["phases"]
        # Explicit margins at each level, and the complete seed x ref x phase table.
        selectors = [(i, None, None) for i in range(len(c["seeds"]))]
        selectors += [(None, j, None) for j in range(len(c["refs_list"]))]
        selectors += [(None, None, p) for p in range(len(phases))]
        selectors += [
            (i, j, p)
            for i in range(len(c["seeds"]))
            for j in range(len(c["refs_list"]))
            for p in range(len(phases))
        ]
        for i, j, p in selectors:
            idx = tuple(slice(None) if n is None else slice(n, n + 1) for n in (i, j, p))
            vals = {k: balanced(x[idx]) for k, x in data.items()}
            for a, arm in enumerate(arms):
                y = primary[idx][..., a]
                groups.append(
                    dict(
                        kind=kind,
                        arm=arm,
                        seed=None if i is None else c["seeds"][i],
                        ref=None if j is None else c["refs_list"][j],
                        phase=None if p is None else phases[p],
                        scheduled=y.size,
                        observed=int(np.isfinite(y).sum()),
                        **{k: number(v[a]) for k, v in vals.items()},
                    )
                )
        if kind == "controlled":
            for p, phase in enumerate(phases):
                for g in range(len(grid) ** 2):
                    idx = (slice(None), slice(None), slice(p, p + 1), slice(g, g + 1))
                    vals = {k: balanced(y[idx]) for k, y in data.items()}
                    for a, arm in enumerate(arms):
                        y = primary[idx][..., a]
                        cells.append(
                            dict(
                                arm=arm,
                                phase=phase,
                                x=grid[g % len(grid)],
                                y=grid[g // len(grid)],
                                scheduled=y.size,
                                n=int(np.isfinite(y).sum()),
                                transferred=int(
                                    np.isfinite(data["conditional"][idx][..., a]).sum()
                                ),
                                **{k: number(v[a]) for k, v in vals.items()},
                            )
                        )
    return summary, paired, groups, cells


def group_contrasts(groups, arms, counts):
    """Report differences on matched schedules, flag unavailable intersections locally."""
    grouped = {}
    for row in groups:
        key = tuple(row[k] for k in ("kind", "seed", "ref", "phase"))
        grouped.setdefault(key, {})[row["arm"]] = row
    fallback = {(r["seed"], r["ref"], r["arm"]) for r in counts if r["fallback"]}
    for (kind, s, r, p), table in grouped.items():
        missing = {name for ss, rr, name in fallback if s in (None, ss) and r in (None, rr)}
        for left, right in contrasts(arms):
            a, b = table[left], table[right]
            if a["observed"] != b["observed"]:
                raise ValueError("Unpaired disturbances in subgroup")
            unavailable = any(".paired." in k and k in missing for k in (left, right))
            comparable = bool(a["observed"]) and not unavailable
            yield dict(
                kind=kind,
                seed=s,
                ref=r,
                phase=p,
                arm=left,
                control=right,
                scheduled=a["scheduled"],
                observed=a["observed"],
                contrast_available=comparable,
                fallback_included=left in missing or right in missing,
                difference=a["recovery"] - b["recovery"] if comparable else None,
            )


def aggregate(m, root, out, through, resume, *, paper=False):
    from ..figure_style import export_mode

    stages = STAGES[: STAGES.index(through) + 1]
    ids = [r["id"] for stage in stages for r in m["rows"][stage]]
    states = statuses(m, root, "small", needed=set(ids))
    problems = [f"{k} {states[k]}" for k in ids if states[k] != "ok"]
    if problems:
        path = out.parent / (out.name + "-incomplete.txt")
        write_text(path, "\n".join(problems) + "\n")
        raise ValueError(f"{len(problems)} missing/invalid rows, see {path}")
    parents = {k: receipt(root / k, k, "quick")["checksum"] for k in ids}
    meta = dict(
        manifest=m["manifest"],
        through=through,
        dependencies=versions(),
        code=code_id(),
        paper=paper,
    )
    tag = dict(N_policy=1, N_WM=m["N_WM"], profile=m["profile"], condition_data=m["condition"])
    with (
        export_mode(paper),
        transaction(out, digest([meta, parents]), dict(meta, **tag), parents, resume),
    ):
        from .diagnostics import summarize

        summarize(m, root, out, through)
        if through == "eval":
            from .figures import figures, table

            data, arms, counts, ledger, fallback = load(m, root)
            c = dict(m["cfg"], refs_list=m["refs"])
            summary, paired, groups, cells = metrics(
                c, data, arms, fallback, m["profile"] == "full"
            )
            for name, rows in [
                ("arms", counts),
                ("handoffs", ledger),
                ("recovery", summary),
                ("contrasts", paired),
                ("groups", groups),
                ("group-contrasts", group_contrasts(groups, arms, counts)),
                ("heatmaps", cells),
            ]:
                write_csv(out / f"{name}.csv", [dict(tag, **row) for row in rows])
            write_json(out / "recovery.json", dict(tag, scores=summary, paired=paired))
            table(out, summary, tag)
            figures(out, c, data["controlled"], arms, tag, fallback)
    print("Saved", out)
