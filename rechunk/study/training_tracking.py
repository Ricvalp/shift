"""Small W&B payloads derived from the same records as the local checkpoints."""

from ..io import read_json


def series(role, arm):
    # A post task shares a W&B run across independently optimized models.
    return role if role != "post" else "post_" + arm.replace(".", "_")


def log_start(run, sdk, prefix, restored, cached):
    axis = f"{prefix}_update"
    run.define_metric(axis)
    run.define_metric(f"{prefix}/*", step_metric=axis, step_sync=False)
    run.summary.update({f"{prefix}/restored_step": restored, f"{prefix}/cached": cached})


def log_curve(run, sdk, prefix, rows):
    # The SDK event index always advances, including during history replay.
    for row in rows:
        values = {f"{prefix}/{k}": v for k, v in row.items() if k != "step"}
        values[f"{prefix}_update"] = row["step"]
        run.log(values)


def log_model(run, sdk, prefix, report):
    choice = next(row for row in report["log"] if row["step"] == report["choice"])
    details = {
        "selected_update": report["choice"],
        "batch_loss_at_choice": choice["loss"],
        "model_sha256": report["model"],
        "parent_sha256": report["parent"],
        "training_key": report["key"],
        "original_windows": report["original_windows"],
        "added_windows": len(report["added_counts"]),
        "demonstration_actions": report["demonstration_actions"],
        "demonstration_observations": report["demonstration_observations"],
    }
    if "validation" in choice:
        details["selected_validation"] = choice["validation"]
    run.summary.update({f"{prefix}/{k}": v for k, v in details.items() if v is not None})


def replay_model(run, sdk, prefix, report):
    log_start(run, sdk, prefix, report["updates"], True)
    log_curve(run, sdk, prefix, report["curve"])
    log_model(run, sdk, prefix, report)


def log_arms(run, sdk, table, models):
    columns = [
        "arm",
        "curve",
        "kind",
        "fallback",
        "labels",
        "distinct",
        "distinct_sources",
        "added_seen",
        "added_total",
        "total",
        "updates",
        "hash",
        "model",
    ]
    rows = []
    for arm, info in table.items():
        # Keep every named control, including empty cohorts mapped to BC.
        curve = "base" if arm == "base" else models[info["model"]]
        rows.append([arm, curve, *(info.get(k) for k in columns[2:])])
    run.log(
        {
            "post/arms": sdk.Table(columns=columns, data=rows),
            "post/unique_models": len(models),
            "post/fallback_arms": sum(a["fallback"] for a in table.values()),
        }
    )


def log_calibration(run, sdk, path):
    report = read_json(path)
    values = {f"limits/{name}": v for name, v in report["limits"].items()}
    values["validation/copy_max_error"] = report["copy_max_error"]
    values["validation/episodes"] = report["counts"]["validation"]
    rows, counts = [], []
    for horizon, strata in report["scores"].items():
        for label, scores in strata.items():
            counts.append(
                [
                    int(horizon),
                    label,
                    scores["n"],
                    scores.get("over_limit"),
                    report["limits"][horizon],
                ]
            )
            for metric, stats in scores.items():
                if isinstance(stats, dict):
                    rows.append(
                        [
                            int(horizon),
                            label,
                            scores["n"],
                            metric,
                            stats["mean"],
                            stats["rms"],
                            stats["p95"],
                        ]
                    )
            if label == "all":
                for metric in ("norm_inf", "object_px", "pusher_px", "rad"):
                    values[f"validation/{metric}_p95_h{horizon}"] = scores[metric]["p95"]
    values["validation/errors"] = sdk.Table(
        columns=["horizon", "stratum", "windows", "metric", "mean", "rms", "p95"], data=rows
    )
    values["validation/exceedances"] = sdk.Table(
        columns=["horizon", "stratum", "windows", "over_limit", "threshold"], data=counts
    )
    run.log(values)
