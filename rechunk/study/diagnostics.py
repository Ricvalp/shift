"""Saved-result summaries for dynamics validation, teacher generation and physics.

No model, optimizer, dataset or simulator is imported here. Teacher diagnostics
are grouped by query source, never pooled across the two proposal conditions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..io import atomic, digest, read_json, seed, write_csv, write_json, write_text

ERRORS = (
    "pusher_px",
    "object_px",
    "rad",
    "pusher_px_s",
    "object_px_s",
    "rad_s",
    "target_px",
    "pose_rms",
)


def _groups(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for values, parts in groups.items():
        yield dict(zip(keys, values, strict=True)), parts


def _strata(rows, keys):
    """Report each cell, each phase and pooled descriptive totals."""
    for by in (("seed", "ref", "phase"), ("seed", "ref"), ("phase",), ()):
        for cat, records in _groups(rows, (*by, *keys)):
            yield dict({"seed": "all", "ref": "all", "phase": "all"}, **cat), records


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _median(values):
    return float(np.median(values)) if len(values) else None


def _describe(values):
    x = [v for v in values if v is not None]
    return {
        "n": len(x),
        "mean": _mean(x),
        "median": _median(x),
        "p95": float(np.quantile(x, 0.95)) if x else None,
    }


def _flatten(values, prefix):
    return {f"{prefix}_{name}": val for name, val in values.items()}


def _training(m, root):
    training, validation = [], []
    for stage in ("wm", "base"):
        for row in m["rows"][stage]:
            path = root / row["id"]
            tr = read_json(path / "training.json")
            choice = next(r for r in tr["log"] if r["step"] == tr["choice"])
            training.append(
                dict(
                    seed=row["seed"],
                    ref=row["ref"],
                    role=stage,
                    updates=tr["updates"],
                    examples=tr["total"],
                    windows=tr["original_windows"],
                    selected=tr["choice"],
                    batch_loss_at_choice=choice["loss"],
                    validation_loss=choice.get("validation"),
                    checkpoint=tr["model"],
                )
            )
            if stage != "wm":
                continue
            report = read_json(path / "calibration.json")
            if report["counts"]["train"] != m["N_WM"]:
                raise ValueError("Inconsistent dynamics training count")
            for length, groups in report["scores"].items():
                for label, scores in groups.items():
                    metrics = {}
                    for name, stats in scores.items():
                        if isinstance(stats, dict):
                            metrics.update(_flatten(stats, name))
                    validation.append(
                        dict(
                            seed=row["seed"],
                            horizon=int(length),
                            stratum=label,
                            windows=scores["n"],
                            failures=scores.get("over_limit"),
                            threshold=report["limits"][length],
                            quantile=report["quantile"],
                            suffix_limit=report["limits"].get("suffix_" + length),
                            support_d5=report["limits"]["support"],
                            copy_max_error=report["copy_max_error"],
                            **metrics,
                        )
                    )
    return training, validation


def _drift(bank, cfg, key):
    """Drift and within-source spread distinguish near-replay from mode collapse."""
    for phase in ("all", *bank["phases"]):
        slots = [s for s in bank["slots"] if phase == "all" or s["phase"] == phase]
        for condition in cfg["conditions"]:
            proposals = [s["proposals"][condition] for s in slots]
            by_source = defaultdict(list)
            for s, p in zip(slots, proposals, strict=True):
                by_source[s["t"]].append(p["applied"])
            spreads = []
            for targets in by_source.values():
                if len(targets) > 1:
                    # RMS across step and coordinate of the unbiased across-draw variance.
                    spreads.append(float(np.sqrt(np.var(targets, axis=0, ddof=1).mean())))
            metrics = {}
            for name in ERRORS:
                for kind in ("drift", "replay_drift"):
                    metrics[f"{kind}_{name}"] = _mean([p[kind][name] for p in proposals])
            yield dict(
                **key,
                phase=phase,
                condition=condition,
                attempts=len(proposals),
                source_count=len(by_source),
                repeats=len(slots) - len(by_source),
                near_expert=sum(p["near_zero"] for p in proposals),
                saturated=sum(bool(np.any(p["saturated"])) for p in proposals),
                threshold_px=cfg["collapse_px"],
                repeated_sources=len(spreads),
                collapsed_sources=sum(x < cfg["collapse_px"] for x in spreads),
                median_spread_px=_median(spreads),
                **_flatten(_describe([p["prefix_rms_px"] for p in proposals]), "rms_px"),
                **metrics,
            )


def _ccil_distances(query, candidates, sd):
    """Nearest input diagnostics in joint pose and arrival-increment coordinates."""

    def wrapped(x):
        return np.arctan2(np.sin(x), np.cos(x))

    def parts(histories):
        current = histories[:, 5:10]
        increment = current - histories[:, :5]
        increment[:, 4] = wrapped(increment[:, 4])
        return current, increment

    pose, inc = parts(candidates)
    out = []
    for start in range(0, len(query), 128):
        p, i = parts(query[start : start + 128])
        dp = p[:, None] - pose
        dp[..., 4] = wrapped(dp[..., 4])
        dv = i[:, None] - inc
        d_pose = np.mean((dp / sd) ** 2, axis=-1)
        d_vel = np.mean((dv / sd) ** 2, axis=-1)
        joint = 0.5 * (d_pose + d_vel)
        out.append(np.sqrt(np.column_stack([d_pose.min(1), d_vel.min(1), joint.min(1)])))
    return np.concatenate(out)


def _ccil_coverage(bank, attempts, key):
    accepted = [a for a in attempts if a["method"] == "ccil" and a["accepted"]]
    history = np.asarray([a["label"]["h"] for a in accepted])
    sd = np.asarray(bank["scale"]["scale"][:5])
    for condition in bank["slots"][0]["proposals"]:
        query = np.asarray([s["proposals"][condition]["query"] for s in bank["slots"]])
        distance = _ccil_distances(query, history, sd) if accepted else None
        for phase in ("all", *bank["phases"]):
            mask = np.array([phase == "all" or s["phase"] == phase for s in bank["slots"]])
            row = dict(
                **key,
                condition=condition,
                phase=phase,
                proposals=int(mask.sum()),
                accepted_inputs=len(accepted),
                radius=0.1,
            )
            for i, name in enumerate(("pose", "arrival", "joint")):
                values = distance[mask, i] if accepted else []
                row.update(_flatten(_describe(values), name))
                row[name + "_covered"] = (
                    int(np.count_nonzero(np.asarray(values) <= 0.1)) if mask.any() else None
                )
            yield row


def _cost(a):
    metrics = a["metrics"]
    return dict(
        seconds=a["seconds"],
        model_calls=a["model_calls"],
        derivative_calls=a["derivative_calls"],
        shared_anchor_seconds=metrics.get("shared_anchor_seconds", 0.0),
        shared_anchor_calls=metrics.get("shared_anchor_calls", 0),
    )


def _attempt(a, key):
    metrics = a["metrics"]
    solver = metrics.get("solver", {})
    failure = solver.get("failure", {})
    spectrum = solver.get("spectrum", failure.get("spectrum", []))
    row = dict(
        **key,
        **_cost(a),
        phase=a["phase"],
        condition=a["condition"],
        method=a["method"],
        proposal=a["proposal"],
        accepted=a["accepted"],
        reasons=a["reasons"],
        primary=a["primary"],
        rank=solver.get("rank", failure.get("rank")),
        sigma_min=min(spectrum) if spectrum else None,
        d5=max(metrics.get("support", []), default=None),
    )
    for name in (
        "anchor_error",
        "query_error",
        "endpoint",
        "suffix",
        "improvement",
        "action_change",
        "change_px",
        "unchanged_error",
    ):
        row[name] = metrics.get(name)
    return row


def _teachers(rows):
    summaries, reasons = [], []
    for key, group in _strata(rows, ("condition", "method")):
        n = len(group)
        yes = sum(r["accepted"] for r in group)
        primary = Counter(r["primary"] for r in group if not r["accepted"])
        all_reasons = Counter(reason for r in group for reason in r["reasons"])
        reasons.append(dict(**key, reason="accepted", primary=yes, any_position=yes, attempts=n))
        for reason, count in sorted(all_reasons.items()):
            reasons.append(
                dict(**key, reason=reason, primary=primary[reason], any_position=count, attempts=n)
            )
        stats = dict(
            **key,
            attempts=n,
            accepted=yes,
            acceptance=yes / n,
            rejected=n - yes,
            rank_histogram=dict(Counter(str(r["rank"]) for r in group)),
        )
        for field in (
            "seconds",
            "derivative_calls",
            "model_calls",
            "shared_anchor_calls",
            "shared_anchor_seconds",
        ):
            stats[field] = sum(r[field] for r in group)
            stats[f"rejected_{field}"] = sum(r[field] for r in group if not r["accepted"])
        for field in (
            "sigma_min",
            "d5",
            "anchor_error",
            "query_error",
            "endpoint",
            "suffix",
            "improvement",
            "action_change",
            "change_px",
            "unchanged_error",
        ):
            stats.update(_flatten(_describe([r[field] for r in group]), field))
        summaries.append(stats)
    return summaries, reasons


def _verify_attempts(cfg, bank, rows, end):
    expected = {}
    if len(bank["slots"]) != cfg["proposals"]:
        raise ValueError("Incomplete proposal bank")
    for draw, slot in enumerate(bank["slots"][:end]):
        if draw != slot["draw"]:
            raise ValueError("Changed draw order")
        expected[(draw, "shared", "ccil")] = slot["pair"]
        for condition in cfg["conditions"]:
            methods = ["lift", "direct"]
            if draw < cfg["screen"] and cfg["fixed_diagnostic"]:
                methods.append("fixed")
            for method in methods:
                expected[(draw, condition, method)] = slot["proposals"][condition]["id"]
    for row in rows:
        k = row["draw"], row["condition"], row["method"]
        slot = bank["slots"][row["draw"]]
        if (
            row["proposal"] != expected.pop(k, None)
            or row["phase"] != slot["phase"]
            or row["t"] != slot["t"]
            or row["id"] != digest([row["proposal"], row["method"]])
        ):
            raise ValueError("Missing or repeated proposal, or changed label identity")
        if row["accepted"] and (row["reasons"] or not row["has_label"]):
            raise ValueError("Invalid accepted label")
    if expected:
        raise ValueError("Incomplete attempt bank")


def _screen(screen, physical, key):
    """Join the two independent checks only after label acceptance has been frozen."""
    observed = {r["id"]: r for r in physical["rows"]}
    if len(observed) != len(physical["rows"]):
        raise ValueError("Duplicate physical attempt")
    for a in screen:
        metrics = a["metrics"]
        solver = metrics.get("solver", {})
        diagnostic = dict(
            **_attempt(a, key),
            t=a["t"],
            draw=a["draw"],
            label_id=a["id"],
            spectrum=solver.get("spectrum", solver.get("failure", {}).get("spectrum")),
            raw_spectrum=solver.get("raw_spectrum"),
            nullity=solver.get("nullity"),
            max_condition=solver.get("max_condition_seen"),
            status=solver.get("reason", solver.get("status")),
            replay_pose_rms=metrics.get("replay_query_raw", {}).get("pose_rms"),
            endpoint_pose_rms=metrics.get("endpoint_raw", {}).get("pose_rms"),
        )
        if a["method"] not in ("lift", "direct"):
            yield diagnostic, None
            continue
        row = observed.pop(a["id"])
        for k in ("method", "phase", "condition", "proposal", "accepted", "draw"):
            if row[k] != a[k]:
                raise ValueError("Physical probe differs from its original label attempt")
        plain = physical["unchanged"][row["proposal"]]
        corrected = row["corrected"] if row["accepted"] else plain
        if corrected is None:
            raise ValueError("Missing simulator branch for accepted label")
        if plain.get("query") != corrected.get("query"):
            raise ValueError("Physical query was not restored consistently")
        for horizon in (4, 8, 16):
            h = str(horizon)
            before = plain["measurements"].get(h)
            after = corrected["measurements"].get(h)
            measured = before is not None and after is not None
            if measured:
                delta = before["pose_rms"] - after["pose_rms"]
                if row["delta"][h] != delta:
                    raise ValueError("Inconsistent simulator benefit")
            else:
                delta = None if row["accepted"] else 0.0
                if h not in row["missing"]:
                    raise ValueError("Missing physical endpoint with no explanation")
            # A rejected correction is never associated with a predicted benefit
            # from an action that the fallback did not actually execute.
            forecast = row["predicted"].get(h) if row["accepted"] else None
            sample = dict(
                **diagnostic,
                horizon=horizon,
                saturated=row["saturation"],
                base_end=row["base_end"],
                corrected_end=row["corrected_end"],
                measured=measured,
                missing=row["missing"].get(h),
                delta=delta,
                predicted=forecast,
                **_flatten(row.get("prediction_error", {}), "query_discrepancy"),
                **_flatten(before or {}, "plain"),
                **_flatten(after or {}, "actual"),
            )
            yield sample, sample
    if observed:
        raise ValueError("Unscheduled physical probes")


def _physical(rows):
    for key, group in _strata(rows, ("condition", "method", "horizon")):
        n = len(group)
        accepted = [r for r in group if r["accepted"]]
        measurable = [r for r in accepted if r["measured"]]
        helped = sum(r["delta"] > 0 for r in measurable)
        deltas = [r["delta"] for r in group if r["delta"] is not None]
        h = key["horizon"]
        report = dict(
            **key,
            attempts=n,
            accepted=len(accepted),
            acceptance=len(accepted) / n,
            fallback=n - len(accepted),
            measured=sum(r["measured"] for r in group),
            measured_accepted=len(measurable),
            unmeasured_accepted=len(accepted) - len(measurable),
            early_prefix_success=sum(
                r["base_end"] is not None and r["base_end"] <= 0 for r in group
            ),
            early_plain_success=sum(r["base_end"] is not None and r["base_end"] < h for r in group),
            early_actual_success=sum(
                r["corrected_end"] is not None and r["corrected_end"] < h for r in group
            ),
            helped=helped,
            helped_all=helped / n,
            helped_accepted=helped / len(accepted) if accepted else None,
            helped_measurable_accepted=helped / len(measurable) if measurable else None,
            available=len(deltas),
            mean_delta=_mean(deltas),
            median_delta=_median(deltas),
            accepted_mean_delta=_mean([r["delta"] for r in measurable]),
            accepted_median_delta=_median([r["delta"] for r in measurable]),
            predicted_mean_delta=_mean(
                [r["predicted"] for r in measurable if r["predicted"] is not None]
            ),
        )
        for field in ("plain", "actual", "query_discrepancy"):
            for name in ERRORS:
                column = f"{field}_{name}"
                report[column] = _mean([r[column] for r in measurable if column in r])
        yield report


def _pairs(rows):
    for key, group in _groups(rows, ("seed", "ref", "phase", "condition", "horizon", "proposal")):
        if len(group) != 2 or {r["method"] for r in group} != {"lift", "direct"}:
            raise ValueError("Incomplete paired physical probe")
        lift, direct = sorted(group, key=lambda a: a["method"] != "lift")
        if lift["base_end"] != direct["base_end"]:
            raise ValueError("Divergent unchanged branches")
        common = lift["accepted"] and direct["accepted"]
        observed = lift["delta"] is not None and direct["delta"] is not None
        yield dict(
            **key,
            common=common,
            available=observed,
            lift=lift["delta"],
            direct=direct["delta"],
            contrast=lift["delta"] - direct["delta"] if observed else None,
        )


def _interval(m, available, key):
    """Cross seeds and refs, then resample paired draws within fixed source strata."""
    data = defaultdict(list)
    for row in available:
        data[row["seed"], row["ref"], row["phase"]].append(row["contrast"])
    seeds = m["cfg"]["seeds"]
    refs = m["refs"]
    cells = {(s, r) for s, r, _ in data}
    summary = dict(
        valid_cells=len(cells),
        effective_seeds=len({k[0] for k in cells}),
        effective_refs=len({k[1] for k in cells}),
        resamples=0,
        crossed_mean=None,
        lower_95=None,
        upper_95=None,
    )
    if len(cells) != len(seeds) * len(refs):
        return summary
    per_cell = defaultdict(list)
    for (s, r, _), vals in data.items():
        per_cell[s, r].extend(vals)
    summary["crossed_mean"] = _mean([np.mean(x) for x in per_cell.values()])
    if m["profile"] != "full" or min(len(seeds), len(refs)) < 2:
        return summary
    b = m["cfg"]["bootstrap"]
    rng = np.random.default_rng(seed("physical-bootstrap", m["manifest"], key))
    # Draw once per occurrence of a seed/reference pair, including repeated
    # cells. Keep fixed phase counts inside that pair and paired arm differences.
    sid = rng.integers(len(seeds), size=(b, len(seeds), 1))
    rid = rng.integers(len(refs), size=(b, 1, len(refs)))
    chosen = sid * len(refs) + rid
    samples = np.zeros(chosen.shape)
    for (s, r), outcomes in per_cell.items():
        cell = seeds.index(s) * len(refs) + refs.index(r)
        mask = chosen == cell
        count = int(mask.sum())
        sums = np.zeros(count)
        for (u, v, _), vals in data.items():
            if (s, r) == (u, v):
                sums += rng.choice(vals, size=(count, len(vals)), replace=True).sum(1)
        samples[mask] = sums / len(outcomes)
    sims = samples.mean((1, 2))
    low, high = np.quantile(sims, [0.025, 0.975])
    return dict(summary, resamples=b, lower_95=float(low), upper_95=float(high))


def _paired_summary(m, rows):
    pairs = list(_pairs(rows))
    for key, group in _strata(pairs, ("condition", "horizon")):
        for subset in ("all", "both_accepted"):
            included = group if subset == "all" else [r for r in group if r["common"]]
            available = [r for r in included if r["available"]]
            report = dict(
                **key,
                subset=subset,
                attempts=len(group),
                included=len(included),
                available=len(available),
                missing=len(included) - len(available),
            )
            for field in ("lift", "direct", "contrast"):
                report.update(_flatten(_describe([r[field] for r in available]), field))
            if key["seed"] == key["ref"] == "all":
                report.update(_interval(m, available, (key, subset)))
            yield report


def _figure(out, samples, tag):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    styles = {"direct": ("#D55E00", "x", "Direct"), "lift": ("#0072B2", "o", "ReCHUNK")}
    fig = Figure(figsize=(8, 7.3), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    plotted = [r for r in samples if r["measured"] and r["accepted"] and r["predicted"] is not None]
    for i, cond in enumerate(("natural", "assisted")):
        for j, k in enumerate((4, 8)):
            ax = axes[j, i]
            panel = [r for r in plotted if r["condition"] == cond and r["horizon"] == k]
            all_rows = [r for r in samples if r["condition"] == cond and r["horizon"] == k]
            for method, (color, marker, _) in styles.items():
                points = [r for r in panel if r["method"] == method]
                if points:
                    ax.scatter(
                        [r["predicted"] for r in points],
                        [r["delta"] for r in points],
                        s=26,
                        linewidth=1.1,
                        marker=marker,
                        alpha=0.72,
                        color=color,
                    )
            ax.axhline(0, color="0.35", lw=0.85, zorder=-1)
            ax.axvline(0, color="0.35", lw=0.85, zorder=-1)
            ax.grid(color="0.92", lw=0.65)
            ax.set_axisbelow(True)
            ax.set_title(f"{cond.capitalize()} · {k} steps", fontsize=11, loc="left")
            accepted = sum(r["accepted"] for r in all_rows)
            ax.text(
                0.02,
                0.98,
                f"{len(panel)} measured / {accepted} accepted / {len(all_rows)} attempted",
                ha="left",
                va="top",
                fontsize=8,
                transform=ax.transAxes,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
            )
            if not panel:
                ax.text(
                    0.5,
                    0.42,
                    "No measurable accepted corrections",
                    fontsize=9,
                    transform=ax.transAxes,
                    ha="center",
                    bbox=dict(facecolor="white", edgecolor="none"),
                )
    xlim, ylim = axes[0, 0].get_xlim(), axes[0, 0].get_ylim()
    lo = min(xlim[0], ylim[0])
    hi = max(xlim[1], ylim[1])
    for ax in axes.flat:
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="0.5", lw=0.85, zorder=-1)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    fig.supxlabel("Predicted reduction in standardized pose RMS", fontsize=10)
    fig.supylabel("Simulator reduction in standardized pose RMS", fontsize=10)
    title = "Preliminary physical screen" if tag["profile"] == "pilot" else "Physical screen"
    fig.suptitle(
        f"{title}  ·  {tag['condition_data']}  ·  $N_{{policy}}=1$, $N_{{WM}}={tag['N_WM']}$",
        fontsize=12,
    )
    handles = [
        Line2D([], [], linestyle="none", color=c, marker=s, label=label)
        for c, s, label in styles.values()
    ]
    handles.append(Line2D([], [], color="0.5", linestyle="--", label="Agreement"))
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=9, frameon=False)
    for ext in ("pdf", "png"):
        with atomic(out / f"ReCHUNK-physical-check.{ext}") as temp:
            fig.savefig(temp, dpi=320, bbox_inches="tight")


def _number(value):
    return "NA" if value is None else f"{value:.4g}"


def _compact_table(rows, tag):
    header = f"{tag['profile']} {tag['condition_data']}"
    if tag["profile"] == "pilot":
        header += " (preliminary)"
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        rf"\multicolumn{{8}}{{l}}{{{header}, $N_{{\rm policy}}=1$, $N_{{\rm WM}}={tag['N_WM']}$}}"
        + r"\\",
        r"Source & Teacher & $k$ & Tried & Passed & Measured$^*$ & Helped/all & Mean $\Delta_k$ \\",
        r"\hline",
    ]
    for row in rows:
        name = "Direct" if row["method"] == "direct" else "ReCHUNK"
        cells = [
            row["condition"],
            name,
            row["horizon"],
            row["attempts"],
            row["accepted"],
            row["measured_accepted"],
            _number(row["helped_all"]),
            _number(row["mean_delta"]),
        ]
        lines.append(" & ".join(map(str, cells)) + r" \\")
    lines += [
        r"\multicolumn{8}{l}{\footnotesize $^*$Measured among accepted. "
        r"Mean includes unchanged fallback and omits missing endpoints.}\\",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def _overall(rows):
    return [r for r in rows if r["seed"] == r["ref"] == r["phase"] == "all"]


def _text(tag, through, reports, paired, teachers, drift):
    lines = [
        "PRELIMINARY" if tag["profile"] == "pilot" else "Full-profile diagnostic",
        f"Policy demonstrations 1, dynamics demonstrations {tag['N_WM']}, "
        f"{tag['condition_data']} reference condition.",
        f"Saved results through {through}. The physical screen is a fixed subset.",
        "Check audit eligibility.csv and summary.json before interpreting benefits.",
        "Rejections use unchanged controls. Missing accepted endpoints remain unmeasured.",
        "Positive benefit means the corrected block moved closer to physical expert replay.",
    ]
    warnings = []
    if tag["condition_data"] == "native":
        warnings.append("Native re-recordings change the public demonstration condition.")
    if any(
        r["condition"] == "natural"
        and r["phase"] == "all"
        and (r["collapsed_sources"] or r["near_expert"] == r["attempts"])
        for r in drift
    ):
        warnings.append(
            "Low natural prefix variation or drift detected. Inspect drift.csv by source."
        )
    if any(not r["accepted"] and r["phase"] == "all" and r["method"] != "fixed" for r in teachers):
        warnings.append(
            "Zero label yield in one or more cells. Inspect teacher-reasons.csv and solver-screen.csv."
        )
    lines.append("\nLabel yield and marginal generation cost")
    for row in _overall(teachers):
        lines.append(
            f"{row['condition']} {row['method']}   {row['accepted']}/{row['attempts']} passed   "
            f"{row['seconds']:.3g} s   {row['model_calls']} model calls   "
            f"{row['derivative_calls']} derivative calls"
        )
    lines.append("\nOpen-loop teacher check")
    for row in reports:
        if row["horizon"] == 16:
            continue
        name = f"{row['condition']} {row['method']} k={row['horizon']}"
        if not row["measured_accepted"]:
            warnings.append(f"{name} has no measurable accepted corrections.")
        elif not row["helped"] or row["accepted_mean_delta"] <= 0:
            warnings.append(
                f"{name} lacks positive mean benefit. Inspect query drift, spectrum and action change."
            )
        lines.append(
            f"{name}   helped {row['helped']}/{row['attempts']} overall   "
            f"{row['helped']}/{row['accepted']} accepted   "
            f"{row['unmeasured_accepted']} accepted unmeasured   "
            f"mean {_number(row['mean_delta'])}   median {_number(row['median_delta'])}"
        )
    lines.append("\nPaired ReCHUNK minus direct on matched, available attempts")
    for row in paired:
        if row["horizon"] == 16:
            continue
        lines.append(
            f"{row['condition']} {row['subset']} k={row['horizon']}   "
            f"n={row['available']}/{row['included']}   mean {_number(row['contrast_mean'])}   "
            f"median {_number(row['contrast_median'])}"
        )
    if warnings:
        lines[1:1] = ["WARNING  " + warning for warning in warnings]
    return "\n".join(lines) + "\n", warnings


def summarize(m: dict, root: Path, out: Path, through: str):
    """Called after the caller verifies the artifact graph through this stage."""
    if through not in {"physical", "labels", "eval"}:
        raise ValueError(f"Unknown diagnostic endpoint {through}")
    cfg = m["cfg"]
    tag = dict(N_policy=1, N_WM=m["N_WM"], profile=m["profile"], condition_data=m["condition"])
    training, validation = _training(m, root)
    tasks = defaultdict(lambda: defaultdict(list))
    for stage in ("bank", "screen", "physical", "labels"):
        for t in m["rows"][stage]:
            tasks[t["seed"], t["ref"]][stage].append(root / t["id"])
    drift, coverage, attempts, screen, physical = [], [], [], [], []
    for (s, r), paths in tasks.items():
        key = {"seed": s, "ref": r}
        (bank_path,) = paths["bank"]
        (screen_path,) = paths["screen"]
        (physical_path,) = paths["physical"]
        bank = read_json(bank_path / "bank.json")
        probe = read_json(physical_path / "physical.json")
        labels = []
        for path in [screen_path] + (paths["labels"] if through != "physical" else []):
            result = read_json(path / "attempts.json")
            if result["parents"] != bank["parents"]:
                raise ValueError("Wrong bank parents")
            if path == screen_path:
                for diagnostic, sample in _screen(result["rows"], probe, key):
                    screen.append(diagnostic)
                    if sample is not None:
                        physical.append(sample)
            for row in result["rows"]:
                attempts.append(_attempt(row, key))
                # Retain only the CCIL inputs beyond one shard.
                labels.append(
                    {
                        k: row[k]
                        for k in (
                            "draw",
                            "condition",
                            "method",
                            "proposal",
                            "t",
                            "phase",
                            "id",
                            "accepted",
                            "reasons",
                        )
                    }
                    | {
                        "label": row["label"] if row["method"] == "ccil" else None,
                        "has_label": row["label"] is not None,
                    }
                )
        _verify_attempts(
            cfg, bank, labels, cfg["screen"] if through == "physical" else cfg["proposals"]
        )
        drift.extend(_drift(bank, cfg, key))
        coverage.extend(_ccil_coverage(bank, labels, key))
    teachers, reasons = _teachers(attempts)
    report = list(_physical(physical))
    pairs = list(_paired_summary(m, physical))
    tables = {
        "training-summary": training,
        "world-model": validation,
        "drift": drift,
        "ccil-coverage": coverage,
        "teacher-yield": teachers,
        "teacher-reasons": reasons,
        "solver-screen": screen,
        "physical-benefit": report,
        "physical-pairs": pairs,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", (dict(tag, **row) for row in rows))
    summary = _overall(report)
    paired = _overall(pairs)
    text, warnings = _text(tag, through, summary, paired, teachers, drift)
    write_text(out / "diagnostic-summary.txt", text)
    write_text(out / "physical-benefit.tex", _compact_table(summary, tag))
    write_json(
        out / "diagnostics.json",
        dict(
            tag,
            through=through,
            manifest=m["manifest"],
            warnings=warnings,
            acceptance=_overall(teachers),
            physical=summary,
            paired=paired,
            shared_anchor_calls=sum(r["shared_anchor_calls"] for r in attempts),
            shared_anchor_seconds=sum(r["shared_anchor_seconds"] for r in attempts),
        ),
    )
    _figure(out, physical, tag)
