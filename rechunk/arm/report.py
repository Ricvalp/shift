"""Saved-data-only figures and deterministic diagnostics. No solver imports."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from rechunk.io import atomic, read_json, write_csv, write_text

STYLE = {
    "direct": ("Direct", "#D55E00", "s"),
    "straight": ("Straight", "#0072B2", "o"),
    "mean": ("Mean waypoint", "#009E73", "^"),
}
ELBOW = {"bent": "-", "extended": "--"}
FIT = (1e-4, 1.5e-4, 2.2e-4, 3.2e-4, 4.7e-4, 6.8e-4, 1e-3)

# Rounded prior checks from the protocol. None enter production or prediction.
PRIOR = {
    "direct": ((15.305611, 24.513026), (15.305622, 24.508568)),
    "straight": ((12.534982, 13.826549), (12.534995, 13.825699)),
    "mean": ((12.534982, 12.534982), (12.534995, 12.536576)),
}


def usable(row):
    return (
        row is not None
        and row["status"] == "resolved"
        and row.get("eerd") is not None
        and math.isfinite(row["eerd"])
        and row["eerd"] > 0
    )


def slope(group):
    """Fixed inclusive seven-point least squares, with no adaptive trimming."""
    candidates = [r for r in group if FIT[0] <= r["epsilon"] <= FIT[-1]]
    rows = sorted(candidates, key=lambda r: r["epsilon"])
    if tuple(r["epsilon"] for r in rows) != FIT:
        return None, "missing or repeated scale"
    if not all(map(usable, rows)):
        return None, "unresolved or nonpositive"
    return np.polyfit(np.log(FIT), np.log([r["eerd"] for r in rows]), 1)[0], "ok"


def _tex(x):
    if x is None:
        return "--"
    if isinstance(x, (float, np.floating)):
        return f"{x:.7g}"
    return str(x).replace("_", r"\_")


def _table(out, name, rows, columns):
    write_csv(out / f"{name}.csv", rows)
    text = [
        r"\begin{tabular}{" + "l" * len(columns) + "}",
        " & ".join(map(_tex, columns)) + r" \\",
        r"\hline",
    ]
    for row in rows:
        text.append(" & ".join(_tex(row.get(k)) for k in columns) + r" \\")
    write_text(out / f"{name}.tex", "\n".join(text + [r"\end{tabular}", ""]))


def _main_tables(report, out):
    rows = report["rows"]
    slopes, limits, refs, reductions, warnings = [], [], [], [], []
    for elbow, beta, method in product(ELBOW, (0, 1), STYLE):
        group = [r for r in rows if (r["elbow"], r["beta"], r["method"]) == (elbow, beta, method)]
        estimate, status = slope(group)
        key = dict(elbow=elbow, beta=beta, method=method)
        slopes.append(dict(key, slope=estimate, status=status, low=FIT[0], high=FIT[-1]))
        if status != "ok":
            warnings.append(f"{key} slope {status}")
        first = next((r for r in group if r["epsilon"] == FIT[0]), None)
        pred = report["predictions"][elbow][beta][method]
        measured = first["quartic"] if usable(first) else None
        relative = measured / pred - 1 if measured is not None and pred != 0 else None
        if relative is not None and abs(relative) > 2e-4:
            warnings.append(f"{key} finite-scale relative difference {relative:g} exceeds 0.02%")
        limits.append(
            dict(
                key,
                predicted=pred,
                measured=measured,
                relative_error=relative,
                epsilon=FIT[0],
                sixth=first["sixth"] if usable(first) else None,
            )
        )
        if elbow == "bent":
            for check, actual, prior in (
                ("limit", pred, PRIOR[method][0][beta]),
                ("finite", measured, PRIOR[method][1][beta]),
            ):
                delta = actual - prior if actual is not None else None
                agrees = delta is not None and abs(delta) <= 1.2e-6
                refs.append(
                    dict(
                        beta=beta,
                        quantity=method,
                        check=check,
                        actual=actual,
                        prior=prior,
                        delta=delta,
                        agrees=agrees,
                    )
                )
                if not agrees:
                    warnings.append(f"{key} {check} rounded reference mismatch {delta}")
    for beta in (0, 1):
        for metric, prior in (("curvature", 0.7393484619), ("vertical", 11.7956334592)):
            value = report["predictions"]["bent"][beta][metric]
            agrees = abs(value - prior) <= 1.2e-10
            refs.append(
                dict(
                    beta=beta,
                    quantity=metric,
                    check="limit",
                    actual=value,
                    prior=prior,
                    delta=value - prior,
                    agrees=agrees,
                )
            )
            if not agrees:
                warnings.append(f"beta={beta} {metric} mismatch")
    for elbow in ELBOW:
        residuals = [r["max_endpoint"] for r in rows if r["elbow"] == elbow and usable(r)]
        if residuals and max(residuals) > 1e-14:
            warnings.append(f"{elbow} maximum endpoint residual {max(residuals):.5g} exceeds 1e-14")
    direct = {(r["elbow"], r["beta"], r["epsilon"]): r for r in rows if r["method"] == "direct"}
    for r in rows:
        base = direct.get((r["elbow"], r["beta"], r["epsilon"]))
        if r["method"] != "direct":
            reduction = 1 - r["eerd"] / base["eerd"] if usable(r) and usable(base) else None
            expected = (
                1 - r["prediction"] / base["prediction"] if base and base["prediction"] else None
            )
            reductions.append(
                dict(
                    elbow=r["elbow"],
                    beta=r["beta"],
                    method=r["method"],
                    epsilon=r["epsilon"],
                    reduction=reduction,
                    predicted=expected,
                )
            )
    _table(out, "slopes", slopes, ["elbow", "beta", "method", "slope", "status"])
    _table(
        out,
        "limits",
        limits,
        ["elbow", "beta", "method", "predicted", "measured", "relative_error"],
    )
    _table(
        out, "references", refs, ["beta", "quantity", "check", "actual", "prior", "delta", "agrees"]
    )
    _table(
        out,
        "reductions",
        reductions,
        ["elbow", "beta", "method", "epsilon", "reduction", "predicted"],
    )
    keys = ["elbow", "beta", "method", "epsilon", "status"]
    residuals = keys + [
        "max_endpoint",
        "min_endpoint_rank",
        "min_hessian_eigenvalue",
        "max_first_order_error",
        "uncertainty_ratio",
        "diagonal_max",
        "quadrature_change",
        "refined_relative",
        "max_forward_error",
    ]
    raw = keys + [
        "mean_raw_distance",
        "mean_raw_squared",
        "mean_fresh_squared",
        "eerd",
        "mean_naive",
        "quartic",
        "sixth",
    ]

    def subset(columns):
        return [{k: r.get(k) for k in columns} for r in rows]

    _table(out, "residuals", subset(residuals), keys + ["max_endpoint", "uncertainty_ratio"])
    _table(out, "distances", subset(raw), keys + ["mean_raw_squared", "eerd"])
    return warnings


def _validate_keys(report):
    cfg = report["cfg"]
    if report["mode"] == "main":
        cols = ("elbow", "beta", "epsilon", "method")
        expected = product(ELBOW, (0, 1), cfg["scales"], STYLE)
    elif report["mode"] == "scalar":
        cols = ("kappa", "beta", "epsilon", "method")
        expected = product((0.0, 1.0), (0, 1), cfg["scalar_scales"], STYLE)
    elif report["mode"] == "waypoint":
        cols = ("epsilon", "waypoint")
        expected = product(cfg["waypoint_scales"], cfg["waypoints"])
    else:
        raise ValueError(report["mode"])
    keys = [tuple(row[k] for k in cols) for row in report["rows"]]
    if set(keys) != set(expected) or len(keys) != len(set(keys)):
        raise ValueError("Saved summary contains missing or duplicated cells")


def _main_figure(plt, report):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(8.0, 6.1))
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.105, top=0.805, hspace=0.12, wspace=0.105)
    for beta, title in enumerate(("Centered", "Biased")):
        top, bottom = axes[:, beta]
        top.set_title(title + rf"  ($\beta={beta}$)")
        top.set_yscale("log")
        top.set_xscale("log")
        bottom.set_xlabel(r"Perturbation scale $\varepsilon$")
        if beta == 0:
            top.set_ylabel(r"EERD  $\mathcal{J}_\varepsilon$")
            bottom.set_ylabel(r"Bent  $\mathcal{J}_\varepsilon/\varepsilon^4$")
        missing = 0
        for elbow, line in ELBOW.items():
            for offset, (method, (_, color, marker)) in enumerate(STYLE.items()):
                rows = sorted(
                    (
                        r
                        for r in report["rows"]
                        if (r["beta"], r["elbow"], r["method"]) == (beta, elbow, method)
                    ),
                    key=lambda row: row["epsilon"],
                )
                x = np.array([r["epsilon"] for r in rows])
                y = np.array([r["eerd"] if usable(r) else np.nan for r in rows])
                missing += np.isnan(y).sum()
                style = dict(
                    color=color,
                    marker=marker,
                    markersize=4.5,
                    markeredgewidth=1.0,
                    markerfacecolor="white",
                    markevery=(offset, 3),
                    linewidth=1.35,
                )
                top.plot(x, y, linestyle=line, **style)
                if elbow == "bent":
                    bottom.axhline(rows[0]["prediction"], color=color, ls=":", lw=1.6, alpha=0.9)
                    bottom.plot(x, y / x**4, **style)
                if method == "direct" and usable(rows[0]):
                    exponent = 4 if elbow == "bent" else 6
                    guide_x = np.array([2.2e-4, 1.8e-3])
                    guide_y = 32 * y[0] * (guide_x / x[0]) ** exponent
                    top.plot(guide_x, guide_y, color=".3", lw=0.9)
                    top.text(guide_x[0], 7 * guide_y[0], rf"$\varepsilon^{exponent}$", color=".25")
        if missing:
            top.text(
                0.97,
                0.04,
                f"{missing} unresolved",
                color="#882255",
                transform=top.transAxes,
                ha="right",
                fontsize=8,
            )
        for ax in (top, bottom):
            ax.grid(True, which="major", color=".91", linewidth=0.65)
            ax.set_axisbelow(True)
    markers = [
        Line2D([], [], color=color, marker=marker, mfc="white", label=label)
        for label, color, marker in STYLE.values()
    ]
    lines = [
        Line2D([], [], color=".25", ls=line, label=elbow.capitalize())
        for elbow, line in ELBOW.items()
    ]
    lines.append(Line2D([], [], color=".25", ls=":", label="Quartic limit (bottom)"))
    fig.legend(
        handles=markers, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=3, frameon=False
    )
    fig.legend(
        handles=lines, loc="upper center", bbox_to_anchor=(0.54, 0.955), ncol=3, frameon=False
    )
    coincident = all(
        usable(r) and r.get("centered_r_diff") == 0.0 and r.get("centered_eerd_diff") == 0.0
        for r in report["rows"]
        if r["beta"] == 0 and r["method"] == "mean"
    )
    caption = (
        "Straight and mean waypoint coincide in the centered column."
        if coincident
        else "Centered agreement unresolved. Inspect diagnostics before interpretation."
    )
    fig.text(0.54, 0.875, caption, ha="center", color=".3", fontsize=8)
    return fig


def _waypoint_figure(plt, report):
    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    for i, eps in enumerate(report["cfg"]["waypoint_scales"]):
        group = sorted(
            (r for r in report["rows"] if r["epsilon"] == eps), key=lambda r: r["waypoint"]
        )
        x = [r["waypoint"] for r in group]
        if i == 0:
            ax.plot(x, [r["prediction"] for r in group], "k--", lw=1.2, label="Predicted limit")
        ax.plot(
            x,
            [r["quartic"] if usable(r) else np.nan for r in group],
            marker=("o", "s", "^")[i % 3],
            markerfacecolor="none",
            markersize=8 - i % 3,
            label=rf"$\varepsilon={eps:g}$",
        )
    ax.set_xlabel(r"Waypoint multiplier $\lambda$")
    ax.set_ylabel(r"Bent, biased  $\mathcal{J}_\varepsilon/\varepsilon^4$")
    ax.legend(frameon=False, ncol=2)
    return fig


def _scalar_figure(plt, report):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), sharey=True, layout="constrained")
    for beta, ax in enumerate(axes):
        ax.set_title(rf"$\kappa=1,\ \beta={beta}$")
        for method, (label, color, marker) in STYLE.items():
            group = sorted(
                (
                    r
                    for r in report["rows"]
                    if r["kappa"] == 1 and r["method"] == method and r["beta"] == beta
                ),
                key=lambda r: r["epsilon"],
            )
            x = [r["epsilon"] for r in group]
            expected = next((r["prediction"] for r in group if "prediction" in r), None)
            if expected is not None:
                ax.axhline(expected, color=color, ls=":", lw=1.5)
            ax.semilogx(
                x,
                [r["quartic"] if usable(r) else np.nan for r in group],
                color=color,
                marker=marker,
                mfc="none",
                label=label,
            )
        ax.set_xlabel(r"Scale $\varepsilon$")
    axes[0].set_ylabel(r"Scalar  $\mathcal{J}_\varepsilon/\varepsilon^4$")
    axes[0].legend(frameon=False, title="Dotted lines show limits", fontsize=8)
    return fig


def render(source, out):
    report = read_json(source / "summary.json")
    _validate_keys(report)
    mode = report["mode"]
    warnings = list(report["flags"])
    if mode == "main":
        warnings += _main_tables(report, out)
        plot, name = _main_figure, "ReCHUNK-two-link-arm"
    elif mode == "waypoint":
        _table(
            out, mode, report["rows"], ["waypoint", "epsilon", "quartic", "prediction", "status"]
        )
        plot, name = _waypoint_figure, "ReCHUNK-waypoint"
    else:
        _table(
            out,
            mode,
            report["rows"],
            ["kappa", "beta", "method", "epsilon", "quartic", "prediction", "status"],
        )
        plot, name = _scalar_figure, "ReCHUNK-scalar"
    write_text(out / "checks.txt", "\n".join(warnings or ["No diagnostic warnings."]) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 10,
        }
    ):
        fig = plot(plt, report)
        try:
            for ext in ("pdf", "png"):
                with atomic(out / f"{name}.{ext}") as path:
                    fig.savefig(path, dpi=450, bbox_inches="tight")
        finally:
            plt.close(fig)
