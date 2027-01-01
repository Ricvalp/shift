"""One reduction over complete paired evaluations, with no simulator calls."""

from collections import defaultdict

import numpy as np

from experiments.pendulum_students import analysis, evaluation, reporting
from rechunk.io import digest, read_json, sha256, write_csv, write_json, write_text

from .pendulum import LATE_RADII, PAIRED, TIMES, B, stages


def scopes(outcomes):
    """Preserve historical denominators while separately testing late recovery."""
    original = [r for r in outcomes if r["branch"] == "original"]
    result = {
        role: [r for r in original if r["role"] == role]
        for role in ("clean", "anchor", "perturbed")
    }
    late = [
        r
        for r in outcomes
        if r["branch"] != "duration" and r["time"] == 350 and r["role"] == "perturbed"
    ]
    result["late"] = late
    for radius in LATE_RADII:
        result[f"late-r{radius:g}"] = [r for r in late if r["radius"] == radius]
    for time in TIMES:
        result[f"duration-t{time}"] = [
            r
            for r in outcomes
            if r["branch"] == "duration" and r["time"] == time and r["role"] == "perturbed"
        ]
    return result


def _check_cases(bank):
    expected = {
        "clean": 1,
        "anchor": 2,
        "perturbed": 8,
        "late": 7,
        **{f"late-r{r:g}": 1 for r in LATE_RADII},
        **{f"duration-t{t}": 4 for t in TIMES},
    }
    for scope, rows in scopes(bank["cases"]).items():
        if not rows or any(not 0 <= r["episode"] < bank["episodes"] for r in rows):
            raise ValueError(f"No valid reset episodes in {scope}")
        counts = np.bincount([r["episode"] for r in rows], minlength=bank["episodes"])
        if not np.all(counts == expected[scope]):
            raise ValueError(f"Unpaired perturbations in {scope}")
    # Check individual branch IDs as well as denominators. A missing time or
    # zero-offset branch cannot be masked by a duplicate from the same episode.
    expected_cases = {("original", "clean", 0, 0.0)}
    for branch in ("original", "duration"):
        for t in TIMES:
            expected_cases.add((branch, "anchor", t, 0.0))
            expected_cases.update((branch, "perturbed", t, r) for r in evaluation.RADII)
    expected_cases.update(
        ("late", "perturbed", 350, r) for r in LATE_RADII if r not in evaluation.RADII
    )
    episodes = defaultdict(list)
    for row in bank["cases"]:
        steps = 300 if row["branch"] == "duration" else evaluation.STEPS - row["time"]
        if row["steps"] != steps:
            raise ValueError("Deadline changed")
        episodes[row["episode"]].append((row["branch"], row["role"], row["time"], row["radius"]))
    if set(episodes) != set(range(bank["episodes"])) or any(
        set(keys) != expected_cases or len(keys) != len(expected_cases)
        for keys in episodes.values()
    ):
        raise ValueError("A required reset case is missing or repeated")


def _fit_records(root, tasks, cfg, dest):
    """Reuse the original 1C/1D checkpoint, exposure and draw-order checks."""
    pools = read_json(root / "labels/pools.json")
    indexed = {(p["B"], p["pool"], p["arm"]): p for p in pools}
    write_csv(dest / "pools.csv", pools)
    # The outer scheduler verifies the artifacts. Hash the files actually consumed
    # here as well, so the recorded Torch lineage must match the model on disk.
    inventory = {"data": (None, {"files": {"d3.npz": sha256(root / "data/d3.npz")}})}
    seen = {}
    fallback = {}
    rows = []
    for task in tasks:
        base = task["arm"] == "base"
        path = task["parent"] if base else task["id"]
        if base:
            inventory[path] = (None, {"files": {"model.pt": sha256(root / path / "model.pt")}})
        if (
            task["pool"] != "control"
            and read_json(root / path / "cohort.json") != indexed[B, task["pool"], task["arm"]]
        ):
            raise ValueError("The training cohort changed")
        fit = read_json(root / path / "fit.json")
        check = dict(
            task,
            name=path,
            B=B if task["pool"] != "control" else 0,
            parent=None if base else task["parent"],
            snapshots=[],
            count=8,
        )
        reporting._check_fit(check, fit, {"cfg": cfg}, inventory, indexed, seen)
        fallback[task["id"]] = fit["fallback"]
        rows.append(
            {
                "fit": path,
                "arm": task["arm"],
                "pool": task["pool"],
                "seed": task["seed"],
                "H": task["H"],
                "K": task["K"],
                "updates": task["updates"],
                "weights": sha256(root / path / "model.pt"),
                "parent": fit["parent_sha256"],
                "inputs": fit["added_sha256"],
                "n_added": fit["n_added"],
                "fallback": fit["fallback"],
            }
        )
    write_csv(dest / "fits.csv", rows)
    return fallback


def _metrics(root, cfg, tasks, bank, fallback, dest):
    # Each equal-size subset is held fixed across fit seeds. Keep the raw subset
    # results and average repetitions within each (fit, episode) for uncertainty.
    by_seed, episodes = [], []
    series, flags, maps = defaultdict(list), defaultdict(bool), defaultdict(list)
    for task in tasks:
        folder = root / task["id"]
        rows = read_json(folder / "outcomes.json")
        analysis.check_outcomes(
            dict(task, name=task["id"]), bank, read_json(folder / "evaluation.json"), rows
        )
        H, arm, pool = task["H"], task["arm"], task["pool"]
        group = "equal" if pool.startswith("equal-") else pool
        fit = task["seed"]
        info = {
            "H": H,
            "K": task["K"],
            "arm": arm,
            "pool": pool,
            "seed": fit,
            "fallback": fallback[task["id"]],
        }
        flags[H, group, arm] |= info["fallback"]
        values = [dict(info, episode=i) for i in range(cfg["episodes"])]
        for name, subset in scopes(rows).items():
            by_seed.append(dict(info, scope=name, **analysis.describe(subset)))
            ids = [r["episode"] for r in subset]
            holds = [r["hold"] for r in subset]
            rates = np.bincount(ids, weights=holds) / np.bincount(ids)
            series[H, group, arm, name, fit].append(rates)
            for record, value in zip(values, rates, strict=True):
                record[name] = value
            if name == "late" and pool == "natural" and arm in PAIRED:
                maps[H, arm].append(holds)
        episodes.extend(values)
    write_csv(dest / "by-seed.csv", by_seed)
    write_csv(dest / "by-episode.csv", episodes)
    return series, flags, maps


def _compare(series, flags, cfg, seeds):
    """Paired differences within each architecture in percentage points."""
    matrices = {}
    for H, pool, arm, scope, fit in series:
        key = H, pool, arm, scope
        if key in matrices:
            continue
        vectors = [series.get((*key, s), ()) for s in seeds]
        if any(len(v) != (cfg["equal_repeats"] if pool == "equal" else 1) for v in vectors):
            raise ValueError(f"Missing fits or subset replicates for {key}")
        matrices[key] = np.mean(vectors, axis=1)
    summary, paired = [], []
    for (H, pool, arm, scope), mat in matrices.items():
        key = H, pool, arm
        info = {"H": H, "pool": pool, "arm": arm, "scope": scope}
        summary.append(
            dict(
                **info,
                hold=float(mat.mean()),
                by_fit=mat.mean(axis=1).tolist(),
                fits=len(seeds),
                fallback=flags[key],
            )
        )
        controls = []
        if pool != "control":
            controls.append(("control", "continued"))
            if arm == "constrained":
                controls.append((pool, "shooting"))
                if pool in ("natural", "matched"):
                    controls.extend([(pool, "direct"), (pool, "lift")])
                if pool == "natural" and cfg["profile"] == "full":
                    controls.extend([(pool, "duplicate"), (pool, "copied")])
            if pool == "natural" and arm in PAIRED:
                controls.extend([("pairwise", arm), ("equal", arm)])
        for ref_pool, ref_arm in controls:
            left = H, ref_pool, ref_arm
            stats = analysis.paired_stats(mat - matrices[*left, scope])
            paired.append(
                dict(
                    **info,
                    ref_pool=ref_pool,
                    ref_arm=ref_arm,
                    seeds=seeds,
                    fallback=flags[key] or flags[left],
                    **stats,
                )
            )
    return summary, paired


def _coordinates(states):
    """Signed angle from upright, independent of the number of windings."""
    angle, speed = states.T
    return np.arctan2(-np.sin(angle), -np.cos(angle)), speed


def _visuals(root, bank, tasks, maps, flags, dest, log):
    """Fixed episode for playback. Compare training coverage with late recovery."""
    from rechunk import figure_style
    from rechunk.recovery.gallery import write_gallery

    late = scopes(bank["cases"])["late"]
    (match,) = [r for r in late if r["episode"] == 0 and r["radius"] == 2]
    case = match["case"]
    expert = evaluation.path(root / "bank", case)[0]
    fit = min(t["seed"] for t in tasks)
    clips = []
    methods = {
        ("control", "continued"): "Continued BC",
        ("natural", "shooting"): "CCIL-MS",
        ("natural", "constrained"): "Constrained PATCH",
    }
    for H in (1, B):
        tracks = {"Expert": expert}
        files = {
            (t["pool"], t["arm"]): root / t["id"] for t in tasks if t["H"] == H and t["seed"] == fit
        }
        for key, title in methods.items():
            label = title + (" (fallback)" if flags[H, *key] else "")
            tracks[label] = evaluation.path(files[key], case)[0]
        stem = f"h{H}-s{fit}-e0-late-2tau"
        log.movie(stem, tracks, dt=bank["dt"])
        clips.append(dest / "motion" / f"{stem}.npz")
    write_gallery(dest, dest / "motion.html", clips)
    test = np.array([[r["theta"], r["omega"]] for r in late])
    with np.load(root / "labels" / f"labels-{B}.npz", allow_pickle=False) as packed:
        # Pilot runs use two anchors out of the full master design.
        use = np.isin(packed["anchor"], read_json(root / "data/anchors.json"))
        queries = packed["query"][use]
        training = {arm: packed["query"][packed[f"{arm}_ids"]] for arm in PAIRED}
    with figure_style.export_mode(False), figure_style.paper_style():
        import matplotlib.pyplot as plt

        for H in (1, B):
            fig, axes = plt.subplots(
                2, 2, sharex="row", sharey="row", figsize=(7.1, 5.7), layout="constrained"
            )
            for col, arm in enumerate(PAIRED):
                coverage, ax = axes[:, col]
                coverage.scatter(
                    *_coordinates(queries), c="#afbac7", s=8, linewidths=0, label="Attempted"
                )
                coverage.scatter(
                    *_coordinates(training[arm]), c="#136969", s=8, linewidths=0, label="Accepted"
                )
                m = ax.scatter(
                    *_coordinates(test),
                    c=np.mean(maps[H, arm], axis=0),
                    s=10,
                    cmap="viridis",
                    vmin=0,
                    vmax=1,
                    linewidths=0,
                )
                label = methods["natural", arm] + (
                    " (fallback)" if flags[H, "natural", arm] else ""
                )
                coverage.text(0.5, 0.98, label, transform=coverage.transAxes, ha="center", va="top")
                coverage.margins(y=0.19)
                for panel in (coverage, ax):
                    panel.set_xlabel(r"$\theta - \pi$ (rad, wrapped)")
            axes[0, 0].set_ylabel(r"Training $\omega$ (rad/s)")
            axes[1, 0].set_ylabel(r"Late test $\omega$ (rad/s)")
            axes[0, 1].legend(loc="center left", bbox_to_anchor=(1, 0.5), handlelength=0.8)
            fig.colorbar(m, ax=axes[1, :], label="Final hold fraction")
            stem = f"h{H}-hold"
            figure_style.save_figure(fig, dest, stem, dpi=200)
            plt.close(fig)
            log.figure(stem, dest / f"{stem}.png")


def _late_patch_vs_shooting(paired):
    """Keep the same training pool on both sides of each policy comparison."""
    rows = [
        r
        for r in paired
        if r["scope"] == "late"
        and r["arm"] == "constrained"
        and r["ref_arm"] == "shooting"
        and r["pool"] == r["ref_pool"]
    ]
    expected = {(h, p) for h in (1, B) for p in ("natural", "matched", "pairwise", "equal")}
    if len(rows) != len(expected) or {(r["H"], r["pool"]) for r in rows} != expected:
        raise ValueError("Missing or repeated late comparison for constrained PATCH vs CCIL-MS")
    return rows


def _markdown(cfg, summary, comparisons):
    data = cfg["data_seed"]
    rows = {(r["H"], r["pool"], r["arm"], r["scope"]): r for r in summary}
    lines = [
        "# Pendulum recovery after disturbances",
        "",
        (
            f"{cfg['profile']} profile, dataset {data}, {cfg['episodes']} resets per fit. "
            "Each student learns from eight demonstrations with exact teachers and a ±3 torque cap."
        ),
        "",
        (
            "**Primary outcome.** Hold within 8° of upright for the final 100 steps after a "
            "disturbance at step 350. Average seven equally weighted radii. "
            "The original column repeats the two-time, four-radius comparison."
        ),
        "",
        "| H | Pool | Arm | Fits | Clean (%) | Original (%) | Late (%) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for (H, pool, arm, scope), item in rows.items():
        if scope != "late":
            continue
        note = " (BC fallback)" if item["fallback"] else ""
        line = f"| {H} | {pool} | {arm}{note} | {item['fits']} |"
        for name in ("clean", "perturbed", "late"):
            line += f" {100 * rows[H, pool, arm, name]['hold']:.2f} |"
        lines.append(line)
    lines += [
        "",
        "## Paired late hold differences",
        "",
        (
            "Constrained PATCH minus CCIL-MS in percentage points. The 95% intervals "
            "resample paired fit seeds and reset episodes within this dataset. "
            "Equal-count subset repeats are averaged before resampling."
        ),
        "",
        "| H | Pool | Difference | 95% interval | Fits won |",
        "|---:|---|---:|---|---:|",
    ]
    for r in comparisons:
        interval = "—" if r["lo_pp"] is None else f"[{r['lo_pp']:+.2f}, {r['hi_pp']:+.2f}]"
        note = " (BC fallback)" if r["fallback"] else ""
        lines.append(
            f"| {r['H']} | {r['pool']}{note} | {r['delta_pp']:+.2f} | "
            f"{interval} | {r['positive_fits']} |"
        )
    lines += [
        "",
        "[Playback](motion.html) · [Paired contrasts](paired.csv) · [Training pools](pools.csv)",
        "",
    ]
    return "\n".join(lines)


def report(root, cfg, seeds, dest, log):
    tasks = next(
        s["tasks"]
        for s in stages(cfg["profile"], seeds, data_seed=cfg["data_seed"])
        if s["name"] == "students"
    )
    bank = read_json(root / "bank/bank.json")
    if digest({k: v for k, v in bank.items() if k != "bank_id"}) != bank["bank_id"]:
        raise ValueError("Modified evaluation design")
    _check_cases(bank)
    fallback = _fit_records(root, tasks, cfg, dest)
    series, flags, maps = _metrics(root, cfg, tasks, bank, fallback, dest)
    summary, paired = _compare(series, flags, cfg, seeds)
    comparisons = _late_patch_vs_shooting(paired)
    write_csv(dest / "summary.csv", summary)
    write_json(dest / "summary.json", summary)
    write_csv(dest / "paired.csv", paired)
    for r in summary:
        if r["scope"] in ("clean", "perturbed", "late"):
            log.metrics(f"h{r['H']}/{r['pool']}/{r['arm']}/{r['scope']}", r)
    for r in comparisons:
        log.metrics(f"late/h{r['H']}/{r['pool']}/paired", r)
    for p in read_json(root / "labels/pools.json"):
        if p["pool"] in ("natural", "pairwise", "matched"):
            log.metrics(f"coverage/{p['pool']}/{p['arm']}", p)
    _visuals(root, bank, tasks, maps, flags, dest, log)
    write_text(dest / "report.md", _markdown(cfg, summary, comparisons))
