"""Saved-data-only reaching figures and feasibility tables."""

import numpy as np

from rechunk.io import atomic, read_json, write_csv, write_text

GRAY = "#55585e"
BLUE = "#0072B2"
GREEN = "#008263"
RED = "#CA5100"
VIOLET = "#9A4E89"
COLORS = dict(unchanged=RED, lift=BLUE, direct=GREEN, fixed=VIOLET)
LABELS = dict(unchanged="Unchanged", lift="ReCHUNK", direct="Direct", fixed="Fixed metric")


def _save(fig, out, stem):
    for suffix in ("pdf", "png"):
        with atomic(out / f"{stem}.{suffix}") as path:
            fig.savefig(path, dpi=400, bbox_inches="tight")


def _base(ax, title, labels=True):
    ax.set_title(title, fontsize=11, loc="left", fontweight="semibold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#e5e6e8", lw=0.45, zorder=-10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, length=2)
    if labels:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")


def _limits(ax, points, minimum=0.025):
    p = np.vstack(points)
    centre = (p.max(0) + p.min(0)) / 2
    width = max(minimum, 1.24 * np.ptp(p[:, 0]), 1.84 * np.ptp(p[:, 1]))
    ax.set_xlim(centre[0] - width / 2, centre[0] + width / 2)
    ax.set_ylim(centre[1] - width / 3, centre[1] + width / 3)


def _note(ax, text, color=GRAY):
    ax.text(
        0.02,
        0.97,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color=color,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
    )


def _reference(ax, pos, case, cfg):
    t, q = case["t"], case["q"]
    end = q + cfg["B"]
    ax.plot(*pos[t : end + 1].T, color=GRAY, lw=1.1, ls=":", zorder=1)
    ax.scatter(*pos[end], facecolors="none", edgecolors=GRAY, s=48, marker="o", zorder=8)


def _prefix(ax, case):
    actual = np.asarray(case["proposal"]["h"])[:, 4:6]
    ax.plot(*actual.T, color=RED, lw=1.9, zorder=4)
    ax.scatter(*actual[-1], color=RED, marker="D", s=20, zorder=6)
    return actual


def _block(ax, data, q, cfg, color, width=2.0, alpha=1.0, mark=True):
    pos = np.asarray(data["h"])[q : q + cfg["B"] + 1, 4:6]
    K = cfg["K"]
    ax.plot(*pos[: K + 1].T, color=color, lw=width, alpha=alpha)
    ax.plot(*pos[K:].T, color=color, lw=width, alpha=alpha, ls="--")
    if mark:
        ax.scatter(*pos[K], s=15, color=color, zorder=5)
        ax.scatter(*pos[-1], s=18, color=color, marker="x", zorder=7)
    return pos


def _panel(ax, case, pos, cfg, method, title, family=False):
    _base(ax, title)
    _reference(ax, pos, case, cfg)
    q = case["q"]
    points = [pos[case["t"] : q + cfg["B"] + 1], _prefix(ax, case)]
    result = case["methods"][method]
    notes = []
    if family:
        shown = 0
        for sample in result["samples"]:
            if sample["s"] == 1:
                continue
            if sample["checks"]["feasible"]:
                points.append(_block(ax, sample, q, cfg, BLUE, 1.0, 0.28, False))
                ax.scatter(*points[-1][0], color=BLUE, s=8, alpha=0.5)
                shown += 1
        requested = len(cfg["homotopy_grid"]) - 1
        if shown != requested:
            notes.append(f"{shown}/{requested} feasible earlier grid points shown")
    if result["final"]:
        points.append(_block(ax, result["final"], q, cfg, COLORS[method]))
        checks = result["final"]["checks"]
        suffix = "  •  collision" if checks["collision"] else ""
        notes.append(f"B position error {1000 * checks['position_error_B_m']:.3g} mm{suffix}")
    failed = not result["final"] or (method != "unchanged" and result["failures"])
    if failed:
        notes.append("Failed   " + ", ".join(result["failures"]))
    _note(ax, "\n".join(notes), RED if failed else GRAY)
    _limits(ax, points)


def _overview(ax, refs, case, cfg):
    from matplotlib.patches import Circle, Rectangle

    _base(ax, "A   Reference and perturbed prefix")
    ax.add_patch(
        Circle((0, 0), cfg["disk_radius_m"], facecolor="#e8e8e8", edgecolor=GRAY, lw=0.8, zorder=0)
    )
    ax.text(0, 0, "Forbidden", fontsize=8, ha="center", va="center")
    for key, ref in refs.items():
        p = np.asarray(ref["h"])[:, 4:6]
        ax.plot(
            *p.T,
            color=GRAY,
            lw=1.4,
            ls=":" if key == case["demo"] else "-",
            alpha=1 if key == case["demo"] else 0.5,
        )
    p = np.asarray(refs[case["demo"]]["h"])[:, 4:6]
    ax.scatter(*p[0], s=30, color=GRAY, marker="s", zorder=4)
    ax.scatter(0.8, 0, s=110, color=GREEN, marker="*", zorder=4)
    ax.text(0.8, -0.12, "Goal", color=GREEN, ha="center")
    a = _prefix(ax, case)
    ax.set_xlim(-0.98, 0.98)
    ax.set_ylim(-0.66, 0.66)
    left, top = a.min(0) - 0.035
    ax.add_patch(
        Rectangle(
            (left, top),
            *np.ptp(a, axis=0) + 0.07,
            facecolor="none",
            edgecolor=RED,
            lw=0.9,
            zorder=6,
        )
    )
    # Place the prefix zoom opposite the selected demo.
    inset = ax.inset_axes([0.04, 0.035 if case["demo"] == "upper" else 0.62, 0.36, 0.34])
    inset.set_aspect("equal", adjustable="box")
    segment = p[case["t"] : case["q"] + 1]
    inset.plot(*segment.T, color=GRAY, lw=1.3, ls=":")
    _prefix(inset, case)
    _limits(inset, [segment, a])
    inset.set(xticks=[], yticks=[])
    inset.spines[:].set_color(RED)


def _velocity(ax, arrivals, cfg):
    _base(ax, "D   Same position, opposite arrival velocity")
    points, speeds, failed = [], [], []
    arrow_time = 0.09
    for case, color in zip(arrivals, (VIOLET, BLUE)):
        proposal = case["proposal"]
        p = np.asarray(proposal["h"])[:, 4:6]
        v = np.asarray(proposal["checks"]["velocity_m_s"])
        speeds.append(v[0])
        points.extend([p, p[-1] + arrow_time * v])
        ax.plot(*p.T, color=color, alpha=0.42, lw=1.0)
        ax.scatter(*p[-2], s=16, facecolors="none", edgecolors=color)
        result = case["methods"]["lift"]
        if result["final"]:
            points.append(_block(ax, result["final"], case["q"], cfg, color, 1.4))
        if result["failures"]:
            failed.append(f"{case['arrival']:+d} " + ", ".join(result["failures"]))
        ax.annotate(
            "",
            xy=p[-1] + arrow_time * v,
            xytext=p[-1],
            arrowprops=dict(color=color, arrowstyle="-|>", lw=1.5, mutation_scale=14),
            zorder=8,
        )
        ax.scatter(*p[-1], s=14, color=GRAY, zorder=7)
    _limits(ax, points, minimum=0.018)
    _note(ax, f"Achieved $v_x$  {speeds[0]:+.3f} and {speeds[1]:+.3f} m/s")
    if failed:
        ax.text(0.02, 0.02, "\n".join(failed), transform=ax.transAxes, color=RED, fontsize=8)


def render(source, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    report = read_json(source / "report.json")
    refs = read_json(source / "refs.json")
    cfg = report["settings"]
    case = read_json(source / "traces" / (report["figure_case"] + ".json"))
    pos = np.asarray(refs[case["demo"]]["h"])[:, 4:6]
    arrivals = [
        read_json(source / "traces" / f"{case['demo']}-arrival-{sign:+d}.json") for sign in (-1, 1)
    ]
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.formatter.useoffset": False}):
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
        fig.subplots_adjust(
            left=0.085, bottom=0.14, right=0.985, top=0.94, wspace=0.23, hspace=0.36
        )
        _overview(axes[0, 0], refs, case, cfg)
        _panel(axes[0, 1], case, pos, cfg, "unchanged", "B   Unchanged continuation")
        _panel(axes[1, 0], case, pos, cfg, "lift", "C   Transport along the prefix path", True)
        _velocity(axes[1, 1], arrivals, cfg)
        items = [
            Line2D([], [], color=GRAY, ls=":", label="Reference"),
            Line2D([], [], color=RED, marker="D", ms=4, label="Perturbed query"),
            Line2D([], [], color=BLUE, alpha=0.35, label="Feasible family ($0≤s<1$)"),
            Line2D(
                [], [], color=GRAY, marker="o", markerfacecolor="none", ls="", label="Rejoin target"
            ),
            Line2D([], [], color=GRAY, marker=".", label="First K actions"),
            Line2D([], [], color=GRAY, ls="--", marker="x", label="Remaining B−K"),
        ]
        fig.legend(
            handles=items, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.012)
        )
        _save(fig, out, "ReCHUNK-planar-reaching")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.65), layout="constrained")
        for ax, method in zip(axes, ("direct", "fixed", "lift")):
            _panel(ax, case, pos, cfg, method, LABELS[method])
        _save(fig, out, "ReCHUNK-planar-direct")
        plt.close(fig)
    rows = [
        dict(method=LABELS[k], **report["methods"][k])
        for k in ("unchanged", "direct", "fixed", "lift")
    ]
    write_csv(out / "feasibility.csv", rows)
    newline = chr(92) * 2
    lines = [r"\begin{tabular}{lrrr}", "Method & Scheduled & Safe & Passed " + newline, r"\hline"]
    for row in rows:
        lines.append("{method} & {attempts} & {safe} & {passed} ".format(**row) + newline)
    lines.append(r"\end{tabular}")
    write_text(out / "feasibility.tex", "\n".join(lines) + "\n")
