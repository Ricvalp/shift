"""Publish selected fields of a completed Push-T report. No analysis or rendering."""

from ..io import read_json


def _file(out, name):
    path = out / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular report file at {path}")
    return path


def _table(sdk, rows, fields):
    # Missing intervals and unmeasurable endpoints remain null in W&B.
    columns = fields.split()
    return sdk.Table(columns=columns, data=[[row.get(k) for k in columns] for row in rows])


def _diagnostics(sdk, report):
    payload = {
        "teacher/shared_anchor_calls": report["shared_anchor_calls"],
        "teacher/shared_anchor_seconds": report["shared_anchor_seconds"],
        "teacher/warning_count": len(report["warnings"]),
        "tables/teacher_yield": _table(
            sdk,
            report["acceptance"],
            "condition method attempts accepted rejected acceptance seconds model_calls "
            "derivative_calls rejected_seconds endpoint_median suffix_median change_px_median",
        ),
        "tables/physical_screen": _table(
            sdk,
            report["physical"],
            "condition method horizon attempts accepted fallback measured_accepted "
            "unmeasured_accepted helped helped_all helped_accepted available mean_delta "
            "median_delta accepted_mean_delta predicted_mean_delta",
        ),
        "tables/physical_lift_minus_direct": _table(
            sdk,
            report["paired"],
            "condition horizon subset attempts included available missing contrast_mean "
            "contrast_median valid_cells effective_refs effective_seeds crossed_mean "
            "resamples lower_95 upper_95",
        ),
    }
    if report["warnings"]:
        payload["tables/warnings"] = sdk.Table(
            columns=["warning"], data=[[w] for w in report["warnings"]]
        )
    if report.get("drift"):
        payload["tables/proposal_drift"] = _table(
            sdk,
            report["drift"],
            "seed ref condition attempts source_count near_expert saturated repeated_sources "
            "collapsed_sources threshold_px median_spread_px rms_px_mean drift_pusher_px "
            "drift_object_px drift_rad drift_pusher_px_s drift_object_px_s drift_rad_s",
        )
    if report.get("rejection_reasons"):
        payload["tables/teacher_reasons"] = _table(
            sdk,
            report["rejection_reasons"],
            "condition method reason primary any_position attempts",
        )
    for r in report["acceptance"]:
        payload[f"acceptance/{r['condition']}_{r['method']}"] = r["acceptance"]
    for r in report["physical"]:
        if r["mean_delta"] is not None:
            name = f"{r['condition']}_{r['method']}_k{r['horizon']}"
            payload[f"physical_mean_delta/{name}"] = r["mean_delta"]
    return payload


def _recovery(sdk, report):
    support = "scheduled observed missing effective_refs effective_seeds available_all_refs"
    payload = {
        "tables/recovery": _table(
            sdk,
            report["scores"],
            f"kind arm any_fallback {support} recovery resamples low95 high95 task_success "
            "conditional peak recovery_s native_success matched_drift_px",
        ),
        "tables/recovery_contrasts": _table(
            sdk,
            report["paired"],
            f"kind arm control fallback_included {support} contrast_available difference "
            "resamples low95 high95",
        ),
    }
    # Keep incomplete comparisons in the tables with their support flags. Emit a
    # separate scalar key when a score includes a zero-yield fallback.
    for r in report["scores"]:
        if r["available_all_refs"] and r["recovery"] is not None:
            name = r["arm"].replace(".", "_")
            suffix = "_includes_bc_fallback" if r["any_fallback"] else ""
            payload[f"recovery_{r['kind']}/{name}{suffix}"] = r["recovery"]
    for r in report["paired"]:
        stem = r["arm"].removesuffix(".lift")
        if (
            stem != r["arm"]
            and r["control"] == stem + ".direct"
            and r["contrast_available"]
            and r["difference"] is not None
        ):
            suffix = "_includes_bc_fallback" if r["fallback_included"] else ""
            key = f"lift_minus_direct_{r['kind']}/{stem.replace('.', '_')}{suffix}"
            payload[key] = r["difference"]
    return payload


def log_report(run, sdk, out, *, through, figures):
    """Mirror aggregate estimates verbatim, keeping the fixed screen and evaluation separate."""
    diagnostics = read_json(_file(out, "diagnostics.json"))
    if diagnostics["through"] != through:
        raise ValueError("Report stage mismatch")
    payload = _diagnostics(sdk, diagnostics)
    names = ["physical-check"]
    if through == "eval":
        recovery = read_json(_file(out, "recovery.json"))
        payload.update(_recovery(sdk, recovery))
        analyses = ["attempt", "paired"]
        if any(".count." in row["arm"] for row in recovery["scores"]):
            analyses.append("count")
        for condition in ("natural", "assisted"):
            for analysis in analyses:
                stem = f"{condition}-{analysis}"
                names.extend([stem, stem + "-magnitude"])
    run.log(payload)
    if figures:
        # Send one saved overview at a time. Never glob unrelated files or phase sheets.
        for name in names:
            png = _file(out, f"ReCHUNK-{name}.png")
            caption = _file(out, f"ReCHUNK-{name}.caption.txt").read_text(encoding="utf-8")
            run.log({f"figures/{name}": sdk.Image(str(png), caption=caption.strip())})
