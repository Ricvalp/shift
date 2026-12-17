"""Fixed conventions for recovery maps, exposure controls and paired comparisons."""

import numpy as np

from ..figure_style import DOUBLE, paper_style, save_figure
from ..io import write_text
from .statistics import mean


def table(out, summary, tag):
    title = (
        ("Preliminary pilot" if tag["profile"] == "pilot" else "Full profile")
        + " / "
        + tag["condition_data"]
    )
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\multicolumn{5}{l}{" + title + r"} \\",
        r"Arm & $N_{\rm policy}$ & $N_{\rm WM}$ & Recovery & 95\% CI \\",
        r"\hline",
    ]
    for row in summary:
        if row["kind"] != "controlled":
            continue
        name = row["arm"].replace("_", r"\_") + ("*" if row["any_fallback"] else "")
        val = "--" if row["recovery"] is None else f"{row['recovery']:.3f}"
        ci = "--" if not row.get("resamples") else f"[{row['low95']:.3f}, {row['high95']:.3f}]"
        lines.append(f"{name} & 1 & {tag['N_WM']} & {val} & {ci} " + r"\\")
    lines += [
        r"\hline",
        r"\multicolumn{5}{l}{* Includes BC fallback for zero yield.} \\",
        r"\end{tabular}",
    ]
    write_text(out / "recovery.tex", "\n".join(lines) + "\n")


def write_caption(out, stem, tag, *notes):
    """Keep provenance and interpretation beside each figure at its native print size."""
    profile = "Preliminary pilot" if tag["profile"] == "pilot" else "Full profile"
    detail = (
        f"{profile}, {tag['condition_data']}. Each policy uses one demonstration. "
        f"The world model uses {tag['N_WM']} demonstrations."
    )
    write_text(out / f"{stem}.caption.txt", "\n".join([detail, *filter(None, notes)]) + "\n")


def _heatmap(ax, grid, edges, values, counts, difference):
    image = ax.pcolormesh(
        edges,
        edges,
        np.ma.masked_invalid(values),
        vmin=-1 if difference else 0,
        vmax=1,
        cmap="RdBu" if difference else "viridis",
    )
    # Normally every cell within a phase has the same trial count. Report that
    # once on the axis so repeating the number doesn't obscure the color scale.
    uniform = np.all(counts == counts[0, 0])
    for iy, y in enumerate(grid):
        for ix, x in enumerate(grid):
            n = counts[iy, ix]
            if n and uniform:
                continue
            value = values[iy, ix]
            dark = abs(value) > 0.55 if difference else value < 0.47
            ax.text(
                x,
                y,
                str(n) if n else r"$\times$",
                ha="center",
                va="center",
                color="white" if n and dark else "black",
                fontsize=9,
            )
    # A two-tone open marker stays visible against both ends of each colormap.
    for color, width in (("white", 2.6), ("black", 1.1)):
        ax.scatter([0], [0], s=95, facecolors="none", edgecolors=color, linewidths=width)
    # Tick all tested offsets. Label five evenly spaced locations and zero.
    # The full profile therefore labels the integers and ticks both half steps.
    selected = {np.argmin(abs(grid - x)) for x in np.linspace(grid[0], grid[-1], 5)}
    labels = [f"${x:g}$" if i in selected or x == 0 else "" for i, x in enumerate(grid)]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(grid, labels=labels)
    ax.set_aspect("equal")
    return image, f"$n={counts[0, 0]}$" if uniform else ""


def _map_sheet(out, name, grid, edges, phases, panels, tag, notes, phase_index=None):
    from matplotlib.figure import Figure

    # Keep the full phase-by-arm overview and provide printable phase sheets.
    if phase_index is None:
        rows, cols = len(phases), len(panels)
        size = (2.65 * cols + 0.5, 2.65 * rows + 1.35)
        indices = range(rows)
        phase_note = ""
    else:
        cols = 2 if len(panels) == 4 else 3
        rows = (len(panels) + cols - 1) // cols
        size = (DOUBLE, (3.15 if cols == 2 else 2.25) * rows + 1.4)
        indices = [phase_index]
        phase_note = f"Phase {phases[phase_index]}."
    fig = Figure(figsize=size, layout="constrained")
    layout = fig.add_gridspec(rows + 1, 2 * cols, height_ratios=[1] * rows + [0.07])
    scales = {}
    for p in indices:
        for j, (label, values, counts, difference) in enumerate(panels):
            i, col = (p, j) if phase_index is None else divmod(j, cols)
            ax = fig.add_subplot(layout[i, 2 * col : 2 * col + 2])
            image, count = _heatmap(ax, grid, edges, values[p], counts[p], difference)
            scales[difference] = image
            if col == 0:
                ax.set_ylabel(phases[p].capitalize())
            else:
                ax.tick_params(labelleft=False)
            if i < rows - 1:
                ax.tick_params(labelbottom=False)
            if phase_index is not None or i == rows - 1:
                ax.set_xlabel(f"({chr(97 + j)}) {label}" + (f"\n{count}" if count else ""))
            elif count:
                ax.set_xlabel(count)
    # One common probability scale and, on primary sheets, one signed scale.
    for difference, image in scales.items():
        if len(scales) == 1:
            span = slice(cols // 2, 2 * cols - cols // 2)
        else:
            span = slice(cols, None) if difference else slice(None, cols)
        bar = fig.colorbar(
            image,
            cax=fig.add_subplot(layout[-1, span]),
            orientation="horizontal",
            ticks=np.linspace(-1 if difference else 0, 1, 5),
        )
        bar.set_label("Recovery difference" if difference else "Recovery probability")
    fig.supxlabel("Requested offset along motion (pusher radii)", fontsize=10)
    fig.supylabel("Normal offset (pusher radii)", fontsize=10)
    # The all-phase inspection sheet can span more than twice the paper width.
    save_figure(fig, out, name, dpi=300 if phase_index is None else 450)
    write_caption(
        out,
        name,
        tag,
        *notes,
        phase_note,
        "Axes show requested target offsets. The circle marks zero disturbance. "
        "Counts give observed trials per cell and × marks missing values.",
    )


def maps(out, grid, phases, panels, tag, notes, name):
    grid = np.asarray(grid, dtype=float)
    step = np.diff(grid)
    edges = np.r_[
        grid[0] - (step[0] / 2 if len(step) else 0.5),
        grid[:-1] + step / 2,
        grid[-1] + (step[-1] / 2 if len(step) else 0.5),
    ]
    prepared = []
    for label, records, difference in panels:
        # Paired subtraction is done on individual trial outcomes, before averaging.
        vals = mean(mean(mean(records, axis=-1), axis=0), axis=0)
        counts = np.isfinite(records).sum((0, 1, 4))
        shape = (len(phases), len(grid), len(grid))
        prepared.append((label, vals.reshape(shape), counts.reshape(shape), difference))
    _map_sheet(out, name, grid, edges, phases, prepared, tag, notes)
    for p, phase in enumerate(phases):
        _map_sheet(out, f"{name}-{phase}", grid, edges, phases, prepared, tag, notes, p)


def _magnitude(out, name, grid, data, primary, arms, tag, notes):
    from matplotlib.figure import Figure

    mag = np.array([np.hypot(x, y) for y in grid for x in grid])
    x = np.unique(mag)
    fig = Figure(figsize=(DOUBLE, 3.2), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True)
    colors = ["#595959", "#B97500", "#009E73", "#D55E00", "#0072B2"]
    for ax, (metric, ylabel, panel) in zip(
        axes,
        [
            ("recovery", "Recovery probability", "(a)"),
            ("peak", "Peak raw coverage", "(b)"),
            ("recovery_s", "Recovery time (s)", "(c)"),
        ],
    ):
        for (label, k), color, marker in zip(primary, colors, "Ds^xo"):
            values = data[metric][..., arms.index(k)]
            # Average directions at a given magnitude, then phases, references, seeds.
            ys = []
            for r in x:
                z = values[:, :, :, mag == r, :]
                for _ in range(5):
                    z = mean(z, axis=-1)
                ys.append(z)
            ax.plot(x, ys, marker=marker, ms=5, mfc="none", mew=1.3, color=color, label=label)
        ax.set(xlabel=panel, ylabel=ylabel)
        if metric != "recovery_s":
            ax.set_ylim(-0.03, 1.03)
    fig.supxlabel("Requested offset magnitude (pusher radii)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save_figure(fig, out, name)
    write_caption(
        out,
        name,
        tag,
        *notes,
        "Peak coverage is measured after handoff. Recovery time includes successes only. "
        "Missing observations produce gaps.",
    )


def figures(out, c, data, arms, tag, fallback):
    with paper_style():
        _figures(out, c, data, arms, tag, fallback)


def _figures(out, c, data, arms, tag, fallback):
    grid, phases = c["grid"], c["phases"]
    for cond in c["conditions"]:
        for analysis in ["attempt", "paired"] + (["count"] if c["equal_count"] else []):
            stem = f"{cond}.{analysis}."
            ccil = stem + "ccil" if analysis == "count" else "ccil"
            primary = [
                ("Frozen base", "base"),
                ("Continued BC", "bc"),
                ("CCIL adaptation", ccil),
                ("Direct", stem + "direct"),
                ("ReCHUNK", stem + "lift"),
            ]
            controls = [
                ("Copied target", stem + "copied"),
                ("Duplicate lift", stem + "dup_lift"),
                ("Duplicate CCIL", stem + "dup_ccil" if analysis == "count" else "dup_ccil"),
            ]
            if analysis != "paired":
                controls.append(("Duplicate direct", stem + "dup_direct"))
            primary = [(label + ("*" if k in fallback else ""), k) for label, k in primary]
            controls = [(label + ("*" if k in fallback else ""), k) for label, k in controls]
            y = data["recovery"]
            panels = [(label, y[..., arms.index(k)], False) for label, k in primary]
            difference = panels[-1][1] - panels[-2][1]
            unavailable = analysis == "paired" and stem + "lift" in fallback
            if unavailable:
                difference = np.full_like(difference, np.nan)
            panels.append(("ReCHUNK $-$ direct", difference, True))
            start = f"ReCHUNK-{cond}-{analysis}"
            comparison = {
                "attempt": "equal attempt budget",
                "paired": "matched direct and lift proposals",
                "count": "equal label count",
            }[analysis]
            notes = [
                f"{cond.capitalize()} proposals, {comparison}, {c['pulse']} test pulse.",
                "An asterisk indicates a BC fallback for zero yield." if fallback else "",
            ]
            contrast = (
                "The paired difference is unavailable because an intersection is empty."
                if unavailable
                else "The signed map shows ReCHUNK minus direct on matched disturbances."
            )
            maps(out, grid, phases, panels, tag, [*notes, contrast], start)
            maps(
                out,
                grid,
                phases,
                [(label, y[..., arms.index(k)], False) for label, k in controls],
                tag,
                notes,
                start + "-controls",
            )
            _magnitude(out, start + "-magnitude", grid, data, primary, arms, tag, notes)
