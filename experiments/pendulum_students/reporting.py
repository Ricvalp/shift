"""Aggregate verified artifacts only. No policy, solver or simulator calls."""

import csv
from collections import defaultdict

from rechunk.io import digest, read_json, write_csv, write_json, write_text

from . import analysis as a
from . import design as d


def _check_fit(task, saved, meta, valid, pools, seen):
    """Check pairing of base checkpoint, exposure and sampled indices before pooling."""
    cfg = meta["cfg"]
    if (
        any(saved[k] != task[k] for k in ("seed", "count", "H", "updates", "snapshots"))
        or any(saved[k] != cfg[k] for k in ("batch", "lr", "width"))
        or saved["final"]["updates"] != task["updates"]
        or saved["selection"] != "last"
    ):
        raise ValueError(f"Budget or model mismatch for {task['name']}")
    if saved["data_sha256"] != valid["data"][1]["files"]["d3.npz"]:
        raise ValueError("Different demonstrations in training")
    parent = task["parent"]
    if not parent:
        if saved["post"] or saved["parent_sha256"] or saved["n_added"] or saved["fallback"]:
            raise ValueError("Base policy must be demonstration-only")
        return
    if not saved["post"] or saved["parent_sha256"] != valid[parent][1]["files"]["model.pt"]:
        raise ValueError("Post-training parent weights differ")
    budget = task["updates"] * cfg["batch"]
    if saved["final"]["examples"] != budget:
        raise ValueError("Post-training draw count mismatch")
    n = 0
    key = (parent, "clean")
    if not task["B"] and saved["fallback"]:
        raise ValueError("Continued BC cannot be a fallback")
    if task["B"]:
        p = pools[task["B"], task["pool"], task["arm"]]
        n = p["single_rows" if task["H"] == 1 else "chunk_rows"]
        if saved["fallback"] != (n == 0):
            raise ValueError("Unmarked empty label pool")
        if n:
            key = (parent, task["B"], p["ids_sha256"])
    if seen.setdefault(key, saved["draw_hashes"][1]) != saved["draw_hashes"][1]:
        raise ValueError("Paired secondary sampling order changed")
    if n != saved["n_added"] or saved["final"]["added_examples"] != (budget // 2 if n else 0):
        raise ValueError("Augmented training exposure mismatch")
    if seen.setdefault(parent, saved["draw_hashes"][0]) != saved["draw_hashes"][0]:
        raise ValueError("Paired clean sampling order changed")


def _fit_table(root, meta, valid, out):
    pools = {}
    if meta["cfg"]["blocks"]:
        source = read_json(root / "data/pools.json")
        pools = {(e["B"], e["pool"], e["arm"]): e for e in source}
        expected = {
            (b, pool, arm) for b in meta["cfg"]["blocks"] for pool in d.POOLS for arm in d.ARMS
        }
        if set(pools) != expected or len(pools) != len(source):
            raise ValueError("Missing or repeated supervision pool")
        for (b, pool, arm), e in pools.items():
            if e["single_rows"] != e["starts"] * b or e["chunk_rows"] != e["starts"]:
                raise ValueError("Incomplete correction windows")
            if arm in ("duplicate", "copied"):
                paired = pools[b, pool, "constrained"]
                if any(e[k] != paired[k] for k in ("starts", "ids_sha256")):
                    raise ValueError("Unpaired copied or duplicate control")
        for B in meta["cfg"]["blocks"]:
            if (
                len({e["ids_sha256"] for e in source if e["pool"] == "matched" and e["B"] == B})
                != 1
            ):
                raise ValueError("Unpaired common support")
        write_csv(out / "pools.csv", source)
    fits = {}
    seen = {}
    ledger = []
    for path, (task, rec) in valid.items():
        if task["stage"] != "fit":
            continue
        saved = read_json(root / path / "fit.json")
        _check_fit(task, saved, meta, valid, pools, seen)
        fits[path] = saved
        ledger.append(
            dict(
                path=path,
                arm=task["arm"],
                pool=task["pool"],
                B=task["B"],
                seconds=rec["last_seconds"],
                checkpoint=rec["files"]["model.pt"],
                **{k: v for k, v in saved.items() if k != "final"},
                **{"final_" + k: v for k, v in saved["final"].items()},
            )
        )
    write_csv(out / "fits.csv", ledger)
    return fits


def _summaries(root, meta, valid, bank, fits, out, logger):
    cfg = meta["cfg"]
    records = []
    controls = []
    by_episode = []
    by_seed = []
    errors = []
    for path, (source, _) in sorted(valid.items()):
        if source["stage"] != "eval":
            continue
        t = source.copy()
        if cfg["split"] == "diagnostic" and t["arm"] != "historical":
            t["pool"] = "diagnostic"
        records.append(t)
        model = fits.get(t["model"])
        if model is None and t["model"] != "data":
            raise ValueError("Missing linked fit")
        fit_ids = (
            set(model["train_ids"])
            if model
            else {c["demo_id"] for c in bank["cases"] if c["role"] == "train"}
        )
        info = dict(
            **a.spec(t),
            policy=a.name(t),
            seed=t["seed"],
            task=path,
            fallback=bool(model and model["fallback"]),
        )
        outcomes = read_json(root / path / "outcomes.json")
        a.check_outcomes(t, bank, read_json(root / path / "evaluation.json"), outcomes)
        for scope, rows in a.groups(outcomes, fit_ids).items():
            by_seed.append(dict(info, scope=scope, **a.describe(rows)))
        by_episode.extend(dict(info, **row) for row in a.episode_means(outcomes))
        if cfg["split"] == "diagnostic":
            stats = read_json(root / path / "diagnostics.json")
            boundary = [r for r in outcomes if r["role"] == "boundary"]
            controls.append(
                dict(
                    info,
                    boundary_holds=sum(r["hold"] for r in boundary),
                    boundary_cases=len(boundary),
                    probe_hold=next(
                        r["hold"]
                        for r in reversed(by_seed)
                        if r["task"] == path and r["scope"] == "probe"
                    ),
                    **stats,
                )
            )
            with (root / path / "errors.csv").open() as f:
                errors.extend(dict(info, **row) for row in csv.DictReader(f))
            logger.metrics(
                f"diagnostic/{info['policy']}/s{t['seed']}",
                {
                    k: v
                    for k, v in stats.items()
                    if k
                    in (
                        "train_rmse",
                        "val_rmse",
                        "clean_expert_rmse",
                        "clean_rmse",
                        "clean_near_rmse",
                        "clean_balance_rmse",
                        "clean_outside_fraction",
                        "perturbed_outside_fraction",
                        "perturbed_rmse",
                        "probe_rmse",
                        "gain_angle",
                        "gain_omega",
                        "spectral_radius",
                        "upright_bias",
                        "linearization_valid",
                        "feedback_smooth",
                    )
                },
            )
    if controls:
        write_csv(out / "diagnostics.csv", controls)
        write_csv(out / "errors.csv", errors)
    write_csv(out / "by-seed.csv", by_seed)
    write_csv(out / "by-episode.csv", by_episode)
    summary = list(a.summarize(by_seed, cfg["seeds"]))
    paired = list(a.comparisons(by_episode))
    write_csv(out / "summary.csv", summary)
    write_json(out / "summary.json", summary)
    if paired:
        write_csv(out / "paired.csv", paired)
    for r in summary:
        if r["scope"] in ("clean", "perturbed", "anchor", "boundary", "probe", "validation") or r[
            "scope"
        ].startswith("radius-"):
            logger.metrics(
                f"{r['scope']}/{r['policy']}",
                {
                    k: r[k]
                    for k in (
                        "occupancy",
                        "hold",
                        "first_upright_penalized_s",
                        "capture_penalized_s",
                        "saturation",
                        "expert_occupancy",
                        "expert_hold",
                        "clipped",
                        "fits",
                        "fallbacks",
                        "cases_per_fit",
                    )
                },
            )
    for r in paired:
        if r["contrast"] in ("continued", "lift", "shooting") and r["scope"] in (
            "clean",
            "perturbed",
        ):
            logger.metrics(
                f"paired/{r['right']}-vs-{r['contrast']}/{r['scope']}-{r['metric']}",
                {k: r[k] for k in ("delta_pp", "lo_pp", "hi_pp", "positive_fits")},
            )
    return records, summary, controls, paired


def _continued_table(paired):
    rows = defaultdict(dict)
    for r in paired:
        if r["contrast"] == "continued":
            rows[r["right"]][r["scope"], r["metric"]] = r
    if not rows:
        return []
    lines = [
        "",
        "## Gains over continued BC",
        "",
        (
            "Differences in percentage points on common seeds and resets. Brackets give exploratory "
            "95% intervals from 2,000 paired resamples of fit seeds and reset episodes. "
            "Positive values favor the listed policy."
        ),
        "",
        "| Policy | Paired fits | Clean hold | Perturbed hold | Clean occupancy | Perturbed occupancy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in sorted(rows.items()):
        record = metrics["clean", "hold"]
        if record["fallback"]:
            label += " (fallback)"
        values = [label, str(len(record["seeds"]))]
        for outcome in ("hold", "occupancy"):
            for scope in ("clean", "perturbed"):
                r = metrics[scope, outcome]
                score = f"{r['delta_pp']:+.2f}"
                if r["lo_pp"] is not None:
                    score += f" [{r['lo_pp']:+.2f}, {r['hi_pp']:+.2f}]"
                values.append(score)
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _text(cfg, summary, controls, paired, inventory, ignored, task):
    diagnostic = cfg["split"] == "diagnostic"
    pending = sum(t["status"] != "verified" for t in inventory)
    lines = [
        "# Pendulum BC diagnostics" if diagnostic else "# Autonomous pendulum policies",
        "",
        f"{cfg['profile'].capitalize()} profile, {cfg['split']} split. {cfg['episodes']} new reset episodes per fit.",
        f"Pending requested tasks {pending}. Unverified stages {len(ignored)}. See inventory.csv and snapshot.json.",
        (
            "The table gives mean upright occupancy and final two-second hold, both in percent. "
            "Each perturbed reset contributes two times and four perturbation radii. "
            "The zero-offset control uses the same times. Each branch is autonomous from its starting state."
        ),
        "",
        "| Policy | Fits | Clean occupancy | Clean hold | Zero-offset occupancy | Perturbed occupancy | Perturbed hold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    table = defaultdict(dict)
    for r in summary:
        table[r["policy"]][r["scope"]] = r
    first = next(iter(table.values()))

    def row(label, group, expert=False):
        clean, anchor, perturbed = (group[k] for k in ("clean", "anchor", "perturbed"))
        fits = "1" if expert else f"{clean['fits']}/{clean['planned_fits']}"
        if clean["fallbacks"] and not expert:
            label += " (fallback)"

        def value(t, k):
            return f"{100 * t[('expert_' if expert else '') + k]:.2f}"

        entries = [
            label,
            fits,
            value(clean, "occupancy"),
            value(clean, "hold"),
            value(anchor, "occupancy"),
            value(perturbed, "occupancy"),
            value(perturbed, "hold"),
        ]
        lines.append("| " + " | ".join(entries) + " |")

    row("Expert", first, True)
    for key, group in table.items():
        row(key, group)
    lines.append("")
    if diagnostic:
        lines.extend(
            [
                (
                    "Training subset size n and optimizer update u identify each fit. "
                    "Historical uses the archived eight-demonstration policy. The 25 balance probes are separate from clean resets. "
                    "Boundary holds use only the original disturbed starts with at least 100 steps left. "
                    "These training-derived states are excluded from the fresh evaluation above."
                ),
                "",
                "| Policy | Seed | Clean expert-path RMSE | On-policy RMSE | Near upright RMSE | Outside support (%) | Upright torque | Probe hold (%) | Boundary holds |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for t in controls:

            def fmt(x):
                return "—" if x is None else f"{x:.4g}"

            # Keep diagnostics and probe outcomes on the same fit.
            entries = [
                t["policy"],
                str(t["seed"]),
                fmt(t["clean_expert_rmse"]),
                fmt(t["clean_rmse"]),
                fmt(t["clean_near_rmse"]),
                fmt(100 * t["clean_outside_fraction"]),
                fmt(t["upright_bias"]),
                fmt(100 * t["probe_hold"]),
                f"{t['boundary_holds']}/{t['boundary_cases']}" if t["boundary_cases"] else "—",
            ]
            lines.append("| " + " | ".join(entries) + " |")
        lines.extend(
            [
                "",
                (
                    "See errors.csv for state coverage and action errors by region. "
                    "Check linearization_valid before interpreting the local spectral radius. "
                    "A nonzero equilibrium torque can prevent upright from being a fixed point."
                ),
                (
                    "The 2, 4 and 8 demonstrations are nested subsets of one draw. "
                    "Fit variation does not cover demonstration-set uncertainty."
                ),
            ]
        )
    else:
        lines.extend(
            [
                (
                    "H is prediction length, K is executed prefix and B is the corrective training window. "
                    "B=0 denotes demonstration-only controls. Compare natural and matched pools separately."
                ),
                (
                    "See pools.csv for retained start counts. Empty pools fall back to continued BC. "
                    "The paired differences in paired.csv are right minus left in percentage points when both policies are present. "
                    "Intervals are exploratory and conditional on the original eight demonstrations. "
                    "One fit yields a point estimate only. A shorter executed prefix on the same fit "
                    "isolates replanning frequency. Changing H also changes supervision and window counts."
                ),
            ]
        )
        lines.extend(_continued_table(paired))
    if task["figures"]:
        lines += ["", "Open motion.html for synchronized pendulum playback."]
    return "\n".join(lines) + "\n"


def report(root, meta, valid, inventory, ignored, out, logger, task):
    cfg = meta["cfg"]
    bank = read_json(root / "bank/bank.json")
    if digest({k: v for k, v in bank.items() if k != "bank_id"}) != bank["bank_id"]:
        raise ValueError("Changed evaluation design")
    write_csv(out / "inventory.csv", inventory)
    fits = _fit_table(root, meta, valid, out)
    records, summary, controls, paired = _summaries(root, meta, valid, bank, fits, out, logger)
    write_text(out / "report.md", _text(cfg, summary, controls, paired, inventory, ignored, task))
    if task["figures"]:
        from . import visuals

        visuals.draw(root, out, cfg, bank, records, summary, logger, task["paper"])
