"""One-column PATCH figures from the reviewed arm, pendulum and pushing records.

Run 'python -m experiments.paper_figures' with TeX, Pycairo, NumPy and
Matplotlib. The outputs in results/paper are ready for inspection before
copying the selected PDFs into paper/figures. This never updates the submodule.
"""

from pathlib import Path

import numpy as np

from experiments import pendulum_projections as pendulum
from experiments.pushing_visuals import ROOT, load
from rechunk.figure_style import SINGLE, export_mode, paper_style, save_figure
from rechunk.io import read_json, sha256

OUT = Path("results/paper")
ARM = Path("results/final/experiment-0/arm")
# Same color roles as the in-text PATCH notation schematic.
INK, EXPERT, QUERY, CORRECTION = "#233347", "#2076A8", "#AF591B", "#26755C"
METHODS = {
    "direct": ("Direct", QUERY, "s"),
    "straight": ("Straight", EXPERT, "o"),
    "mean": ("Mean waypoint", CORRECTION, "^"),
}


def arm_data():
    checks = {
        name: h
        for h, name in (
            line.split(maxsplit=1) for line in (ARM / "SHA256SUMS").read_text().splitlines()
        )
    }
    path = ARM / "run/summary.json"
    if sha256(path) != checks["./run/summary.json"]:
        raise ValueError("Arm data differ from the selected archive")
    report = read_json(path)
    scales = report["cfg"]["scales"]
    rows = report["rows"]
    curves = {}
    for elbow in ("bent", "extended"):
        for beta in (0, 1):
            for method in METHODS:
                key = elbow, beta, method
                group = sorted(
                    [r for r in rows if (r["elbow"], r["beta"], r["method"]) == key],
                    key=lambda r: r["epsilon"],
                )
                if [r["epsilon"] for r in group] != scales or any(
                    r["status"] != "resolved" or r["pairs"] != 256 or r["eerd"] <= 0 for r in group
                ):
                    raise ValueError(f"Incomplete arm data for {key}")
                curves[key] = np.array([r["eerd"] for r in group])
    return np.array(scales), curves, report["predictions"]["bent"]


def axes_style(ax):
    ax.tick_params(length=2.6, width=0.75, pad=2, colors=INK)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
        spine.set_color(INK)
    ax.minorticks_off()


def scaling_guide(ax, x, y, power):
    # A true power-law segment in log-log coordinates.
    ratio = 4.5
    ax.plot([x, x * ratio], [y, y * ratio**power], color=INK, lw=1.05)
    ax.annotate(
        f"${power}$",
        (x * ratio**0.5, y * ratio ** (power * 0.5)),
        xytext=((-5, 4) if power == 4 else (5, -4)),
        textcoords="offset points",
        ha="center",
        va="center",
        color=INK,
        fontsize=9,
    )


def arm(plt, Line2D):
    eps, curves, limits = arm_data()
    fig, grid = plt.subplots(
        2,
        2,
        sharex=True,
        sharey="row",
        figsize=(SINGLE, 2.63),
        gridspec_kw={"height_ratios": [1.25, 1]},
    )
    fig.subplots_adjust(left=0.196, right=0.988, top=0.845, bottom=0.157, wspace=0.10, hspace=0.13)
    for beta in (0, 1):
        up, lo = grid[:, beta]
        up.set_xscale("log")
        up.set_yscale("log")
        up.set(xlim=(6.3e-5, 7.3e-2), ylim=(1e-25, 1e-3), yticks=[1e-22, 1e-16, 1e-10, 1e-4])
        lo.set(ylim=(10.5, 32), yticks=[12, 20, 28], xticks=[1e-4, 1e-3, 1e-2])
        for ax in (up, lo):
            axes_style(ax)
            ax.tick_params(labelleft=beta == 0)
        up.text(
            0.50,
            1.015,
            "Centered" if beta == 0 else "Biased",
            transform=up.transAxes,
            color=INK,
            va="bottom",
            ha="center",
            fontsize=9,
        )
        for j, (m, (_, color, shape)) in enumerate(METHODS.items()):
            # All scales are connected. Offset the symbols, never the data.
            for elbow, style in (("bent", "-"), ("extended", (0, (3, 1.7)))):
                up.plot(
                    eps,
                    curves[elbow, beta, m],
                    color=color,
                    lw=1.12,
                    ls=style,
                    marker=shape,
                    ms=3.65,
                    markevery=(j, 6),
                    mec=color,
                    mew=0.92,
                    mfc="white",
                    zorder=3,
                )
            lo.axhline(limits[beta][m], ls=(0, (3, 1.8)), lw=0.83, color=color)
            lo.plot(
                eps,
                curves["bent", beta, m] / eps**4,
                color=color,
                lw=1.25,
                marker=shape,
                ms=3.7,
                markevery=(j, 4),
                mew=0.88,
                mfc="white",
                zorder=3,
            )
        scaling_guide(up, 1.5e-4, 2e-11, 4)
        scaling_guide(up, 0.003, 1e-20, 6)
    grid[0, 0].set_ylabel("EERD", labelpad=1.3)
    grid[1, 0].set_ylabel(r"EERD / $\varepsilon^4$", labelpad=4)
    fig.align_ylabels(grid[:, 0])
    fig.text(0.587, 0.008, r"Perturbation scale $\varepsilon$", ha="center", va="bottom")
    keys = [
        Line2D([], [], label=label, c=col, lw=1.45, marker=shape, ms=4, mfc="white", mew=0.95)
        for label, col, shape in METHODS.values()
    ]
    fig.legend(
        handles=keys,
        loc="upper center",
        ncol=3,
        fontsize=9,
        handlelength=1.6,
        columnspacing=1.2,
        handletextpad=0.45,
        borderaxespad=0,
        borderpad=0.22,
    )
    save_figure(fig, OUT, "arm-scaling")
    plt.close(fig)


def draw_pushing(ax):
    *_, xy, labels, info = load(ROOT)
    if info["accepted"] != 184 or info["seed"] != 3321:
        raise ValueError("Unexpected pushing run")
    # Keep all positions in mm. A labelled 3:1 ratio between axis scales
    # resolves millimetre deviations at the manuscript's single-column size.
    for s in labels:
        ax.plot(*s.xy.T, color=CORRECTION, lw=0.55, alpha=0.72, solid_capstyle="round")
    ax.plot(*xy.T, color=EXPERT, lw=2.0, solid_capstyle="round", zorder=3)
    ax.scatter(*np.stack([s.xy[0] for s in labels]).T, c=QUERY, marker="o", s=3.0, lw=0, zorder=4)
    points = {s.start: s.xy[-1] for s in labels}
    ax.scatter(
        *np.stack(list(points.values())).T, c=INK, ec="white", lw=0.55, s=13, marker="D", zorder=5
    )
    for j in (3, 70):
        ax.annotate(
            "",
            xy=xy[j + 1],
            xytext=xy[j - 1],
            arrowprops=dict(
                arrowstyle="-|>", mutation_scale=9, shrinkA=0, shrinkB=0, color=EXPERT, lw=1.0
            ),
        )
    ax.set(
        xlim=(-274, 194), ylim=(15, 83), xticks=[-250, -150, -50, 50, 150], yticks=[20, 40, 60, 80]
    )
    ax.set_aspect(3, adjustable="box")
    axes_style(ax)
    ax.set_ylabel("Pusher $y$ (mm)", labelpad=2)
    ax.set_xlabel("Pusher $x$ (mm)", labelpad=1)


def pushing(plt):
    fig, ax = plt.subplots(figsize=(SINGLE, 1.64))
    fig.subplots_adjust(left=0.166, right=0.99, top=0.867, bottom=0.238)
    draw_pushing(ax)
    pendulum.legend(fig, phase=True, shared=False)
    save_figure(fig, OUT, "pushing-corrections")
    plt.close(fig)


def corrections(plt):
    """Keep both panels at their original print scale with a single legend."""
    expert, labels, _, info = pendulum.read_episode(pendulum.ROOT, 82)
    if (info["horizon"], info["recovered"], info["proposals"]) != (64, 32, 48):
        raise ValueError("Unexpected pendulum demonstration")
    labels.sort(key=lambda s: (s.time, s.start))
    # Specify the heights in inches to preserve the original pusher aspect.
    left, width = 0.166, 0.82
    swing_h, push_h = 2.26 * 0.722, SINGLE * width * 3 * 68 / 468
    bottom, gap, top = 0.39, 0.53, 0.23
    height = bottom + push_h + gap + swing_h + top
    fig = plt.figure(figsize=(SINGLE, height))
    swing = fig.add_axes((left, (bottom + push_h + gap) / height, width, swing_h / height))
    push = fig.add_axes((left, bottom / height, width, push_h / height))
    with plt.rc_context({"path.simplify": False}):
        pendulum.draw(swing, expert, labels, "angle-angular-velocity")
    draw_pushing(push)
    pendulum.legend(fig, phase=True, shared=False)
    save_figure(fig, OUT, "pendulum-pushing-corrections")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with export_mode(True), paper_style():
        from matplotlib import pyplot as plt
        from matplotlib.lines import Line2D

        with plt.rc_context({"text.color": INK, "axes.labelcolor": INK}):
            arm(plt, Line2D)
            pushing(plt)
            corrections(plt)
