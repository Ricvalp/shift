"""Saved-data-only reaching figures and feasibility tables."""

import numpy as np

from rechunk.figure_style import DOUBLE, paper_style, save_figure
from rechunk.io import read_json, write_csv, write_text

GRAY = "#45494F"
PREFIX = "#A2273F"
BLUE = "#0072B2"
GREEN = "#008263"
RED = "#CA5100"
VIOLET = "#904583"
COLORS = {"unchanged": RED, "lift": BLUE, "direct": GREEN, "fixed": VIOLET}
LABELS = {"unchanged": "Unchanged", "lift": "ReCHUNK", "direct": "Direct", "fixed": "Fixed metric"}


def _base(ax, letter, *, unit="m", ylabel=True, ticks=4):
    from matplotlib.ticker import MaxNLocator

    ax.set_aspect("equal", adjustable="box")
    ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=ticks))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_xlabel(f"$x$ ({unit})")
    if ylabel:
        ax.set_ylabel(f"$y$ ({unit})")
    ax.text(0.01, 0.99, f"({letter})", transform=ax.transAxes, ha="left", va="top", weight="bold")


def _limits(ax, points, minimum=0.025):
    p = np.vstack(points)
    x, y = (p.max(0) + p.min(0)) / 2
    # Reserve the upper strip for the panel letter and any feasibility flags.
    width = max(minimum, 1.18 * np.ptp(p[:, 0]), 2.15 * np.ptp(p[:, 1]))
    height = width / 1.5
    ax.set_xlim(x - width / 2, x + width / 2)
    ax.set_ylim(y - 0.43 * height, y + 0.57 * height)


def _status(result):
    """Short flags only. The attempt ledger retains every simultaneous failure."""
    reasons = result["failures"]
    final = result["final"]
    checks = final["checks"] if final else {}
    flags = []
    if "collision" in reasons or checks.get("collision"):
        flags.append("Collision")
    elif not final:
        flags.append("Failed")
    elif reasons:
        if "bounds" in reasons:
            flags.append("Bounds")
        elif "endpoint" in reasons:
            flags.append("Endpoint miss")
        elif "suffix" in reasons:
            flags.append("Suffix miss")
        else:
            flags.append("Failed")
    if checks.get("ambiguous_crossing"):
        flags.append("Route ambiguous")
    return "\n".join(flags)


def _reference(ax, pos, case, cfg):
    t, q = case["t"], case["q"]
    end = q + cfg["B"]
    ax.plot(*pos[t : end + 1].T, color=GRAY, lw=1.6, ls=":", zorder=1)
    ax.scatter(*pos[end], facecolors="none", edgecolors=GRAY, s=78, marker="o", lw=1.3, zorder=8)


def _prefix(ax, case):
    actual = np.asarray(case["proposal"]["h"])[:, 4:6]
    ax.plot(*actual.T, color=PREFIX, lw=2, zorder=4)
    ax.scatter(*actual[-1], color=PREFIX, marker="D", s=23, zorder=6)
    return actual


def _block(ax, data, q, cfg, color, *, faint=False, scale=1.0):
    pos = scale * np.asarray(data["h"])[q : q + cfg["B"] + 1, 4:6]
    K = cfg["K"]
    style = {"color": color, "lw": 1.1 if faint else 2, "alpha": 0.32 if faint else 1}
    ax.plot(*pos[: K + 1].T, **style)
    ax.plot(*pos[K:].T, **style, ls="--")
    if faint:
        ax.scatter(*pos[0], s=10, color=color, alpha=0.5)
    else:
        ax.scatter(*pos[K], s=24, color=color, zorder=5)
        ax.scatter(*pos[-1], s=24, color=color, marker="x", lw=1.6, zorder=7)
    return pos


def _panel(ax, case, pos, cfg, method, letter, *, family=False, compact=False):
    _base(ax, letter, ylabel=not compact or letter == "a", ticks=3 if compact else 4)
    _reference(ax, pos, case, cfg)
    q = case["q"]
    points = [pos[case["t"] : q + cfg["B"] + 1], _prefix(ax, case)]
    result = case["methods"][method]
    flags = []
    if family:
        shown = 0
        for sample in result["samples"]:
            if sample["s"] < 1 and sample["checks"]["feasible"]:
                points.append(_block(ax, sample, q, cfg, BLUE, faint=True))
                shown += 1
        requested = len(cfg["homotopy_grid"]) - 1
        if shown != requested:
            flags.append(f"Feasible {shown}/{requested}")
    if result["final"]:
        points.append(_block(ax, result["final"], q, cfg, COLORS[method]))
    status = _status(result)
    if status:
        flags.append(status)
    if flags:
        ax.text(
            0.99,
            0.99,
            "\n".join(flags),
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=PREFIX,
            fontsize=9,
        )
    return points


def _overview(ax, refs, case, cfg):
    from matplotlib.patches import Circle, Rectangle

    _base(ax, "a")
    ax.add_patch(
        Circle(
            (0, 0),
            cfg["disk_radius_m"],
            facecolor="white",
            edgecolor=GRAY,
            lw=1.2,
            hatch="///",
            zorder=0,
        )
    )
    for key, ref in refs.items():
        p = np.asarray(ref["h"])[:, 4:6]
        ax.plot(
            *p.T,
            color=GRAY,
            lw=1.7,
            ls=":" if key == case["demo"] else "-",
            alpha=1 if key == case["demo"] else 0.55,
        )
    h = np.asarray(refs[case["demo"]]["h"])
    p, goal = h[:, 4:6], h[0, 6:8]
    ax.scatter(*p[0], s=35, color=GRAY, marker="s", zorder=4)
    ax.scatter(*goal, s=115, color=GREEN, marker="*", zorder=4)
    ax.annotate("Goal", goal, xytext=(0, -9), textcoords="offset points", ha="center", va="top")
    actual = _prefix(ax, case)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-2 / 3, 2 / 3)
    segment = p[case["t"] : case["q"] + 1]
    zoom = np.vstack((segment, actual))
    ax.add_patch(
        Rectangle(
            zoom.min(0) - 0.025,
            *(np.ptp(zoom, axis=0) + 0.05),
            facecolor="none",
            edgecolor=PREFIX,
            lw=1,
            zorder=6,
        )
    )
    # The lower left corner leaves both demonstrated routes visible.
    inset = ax.inset_axes([0.02, 0.02, 0.27, 0.27])
    inset.set_aspect("equal", adjustable="box")
    inset.plot(*segment.T, color=GRAY, lw=1.5, ls=":")
    _prefix(inset, case)
    _limits(inset, [segment, actual])
    inset.set(xticks=[], yticks=[])
    inset.spines[:].set_visible(True)
    inset.spines[:].set_color(PREFIX)
    inset.spines[:].set_linewidth(1)


def _velocity(ax, arrivals, pos, cfg):
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy

    _base(ax, "d", unit="mm")
    target = 1000 * pos[arrivals[0]["q"] + cfg["B"]]
    points, items = [target], []
    ax.scatter(*target, facecolors="none", edgecolors=GRAY, s=78, marker="o", lw=1.3, zorder=8)
    arrow_time = 0.09
    # The velocity vectors lie on top of the last prefix segments. Translate
    # both ends in display space so direction, scale and all positions survive.
    offset_pt = 12
    arrow_coords = offset_copy(ax.transData, fig=ax.figure, y=offset_pt, units="points")
    origins = set()
    for case, color in zip(arrivals, (VIOLET, BLUE)):
        proposal = case["proposal"]
        p = 1000 * np.asarray(proposal["h"])[:, 4:6]
        v = np.asarray(proposal["checks"]["velocity_m_s"])
        head = p[-1] + 1000 * arrow_time * v
        points.extend([p, head])
        ax.plot(*p.T, color=color, alpha=0.5, lw=1.3)
        ax.scatter(*p[-2], s=24, facecolors="white", edgecolors=color, lw=1.3, zorder=6)
        result = case["methods"]["lift"]
        if result["final"]:
            points.append(_block(ax, result["final"], case["q"], cfg, color, scale=1000))
        origin = tuple(p[-1])
        if origin not in origins:
            origins.add(origin)
            ax.annotate(
                "",
                xy=origin,
                xytext=(0, offset_pt),
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-", ls=":", lw=1.2, color=GRAY, shrinkA=0, shrinkB=0),
            )
            ax.scatter(*origin, s=20, color=GRAY, zorder=9)
        ax.annotate(
            "",
            xy=head,
            xytext=origin,
            xycoords=arrow_coords,
            textcoords=arrow_coords,
            arrowprops={
                "color": color,
                "arrowstyle": "-|>",
                "lw": 1.8,
                "mutation_scale": 14,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=8,
        )
        status = _status(result)
        label = f"${v[0]:+.3f}$ m/s"
        if status:
            label += "\n" + status
        items.append(
            Line2D([], [], color=color, ls="", marker="<" if v[0] < 0 else ">", label=label)
        )
    _limits(ax, points, minimum=18)
    ax.legend(
        handles=items,
        loc="upper right",
        ncols=2,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.3,
        columnspacing=0.8,
        borderaxespad=0,
        borderpad=0.1,
    )


def _legend(fig, methods, cfg, *, family=False):
    from matplotlib.lines import Line2D

    # Figure legends fill each column from top to bottom. Keep line and event
    # keys in matching positions between the main and comparison figures.
    methods = [
        Line2D([], [], color=COLORS[key], label=f"({letter}) {LABELS[key]}")
        for letter, key in methods
    ]
    if family:
        methods.append(Line2D([], [], color=BLUE, alpha=0.4, label=r"$0\leq s<1$"))
    items = [
        Line2D([], [], color=GRAY, ls=":", label="Reference"),
        Line2D([], [], color=PREFIX, marker="D", ms=5, label="Perturbed prefix"),
        *methods,
        Line2D([], [], color=GRAY, marker="o", mfc="none", ls="", label="Rejoin target"),
        Line2D([], [], color=GRAY, marker="o", ms=4, label=f"Steps 1-{cfg['K']}"),
        Line2D([], [], color=GRAY, ls="--", marker="x", label=f"Steps {cfg['K'] + 1}-{cfg['B']}"),
    ]
    fig.legend(
        handles=items,
        loc="outside lower center",
        ncols=4,
        frameon=False,
        handlelength=2,
        handletextpad=0.5,
        columnspacing=1.3,
    )


def render(source, out):
    import matplotlib.pyplot as plt

    report = read_json(source / "report.json")
    refs = read_json(source / "refs.json")
    cfg = report["settings"]
    case = read_json(source / "traces" / (report["figure_case"] + ".json"))
    pos = np.asarray(refs[case["demo"]]["h"])[:, 4:6]
    arrivals = [
        read_json(source / "traces" / f"{case['demo']}-arrival-{sign:+d}.json") for sign in (-1, 1)
    ]
    with paper_style():
        fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 5.3), layout="constrained")
        try:
            _overview(axes[0, 0], refs, case, cfg)
            methods = [("b", "unchanged"), ("c", "lift")]
            points = _panel(axes[0, 1], case, pos, cfg, "unchanged", "b")
            points.extend(_panel(axes[1, 0], case, pos, cfg, "lift", "c", family=True))
            for ax in (axes[0, 1], axes[1, 0]):
                _limits(ax, points)
            _velocity(axes[1, 1], arrivals, pos, cfg)
            _legend(fig, methods, cfg, family=True)
            save_figure(fig, out, "ReCHUNK-planar-reaching")
        finally:
            plt.close(fig)

        fig, axes = plt.subplots(
            1, 3, sharex=True, sharey=True, figsize=(DOUBLE, 2.5), layout="constrained"
        )
        try:
            methods = [("a", "direct"), ("b", "fixed"), ("c", "lift")]
            points = []
            for ax, (letter, method) in zip(axes, methods):
                points.extend(_panel(ax, case, pos, cfg, method, letter, compact=True))
            _limits(axes[0], points)
            _legend(fig, methods, cfg)
            save_figure(fig, out, "ReCHUNK-planar-direct")
        finally:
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
