"""Planar push recovery maps in requested velocity-offset coordinates."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from textwrap import fill

import numpy as np

from ..figure_style import DOUBLE, paper_style
from ..io import atomic


def _grid(rows):
    draws = defaultdict(list)
    policies = {}
    phases = {}
    for row in rows:
        phase, policy = row["phase"], row["policy"]
        x, y = float(row["dx"]), float(row["dy"])
        if not (np.isfinite(x) and np.isfinite(y) and row["success"] in (True, False)):
            raise ValueError("Recovery maps require finite offsets and binary success")
        fallback = row.get("fallback", False)
        if policies.setdefault(policy, fallback) != fallback:
            raise ValueError(f"{policy} mixes fallback and trained trials")
        phases[phase] = None
        draws[phase, policy, x, y].append(int(row["success"]))
    if not draws:
        raise ValueError("No handoff trials for the recovery map")
    xs = sorted({key[2] for key in draws})
    ys = sorted({key[3] for key in draws})
    shape = (len(policies), len(phases), len(ys), len(xs))
    scores, counts = np.full(shape, np.nan), np.zeros(shape, dtype=int)
    for i, method in enumerate(policies):
        for j, phase in enumerate(phases):
            for iy, y in enumerate(ys):
                for ix, x in enumerate(xs):
                    values = draws.get((phase, method, x, y))
                    if values:
                        scores[i, j, iy, ix] = np.mean(values)
                        counts[i, j, iy, ix] = len(values)
    labels = [p + (" (BC)" if fallback else "") for p, fallback in policies.items()]
    return labels, list(phases), np.array(xs), np.array(ys), scores, counts


def _edges(values, spacing):
    if len(values) == 1:
        return values[0] + np.array([-spacing / 2, spacing / 2])
    mids = (values[:-1] + values[1:]) / 2
    return np.r_[2 * values[0] - mids[0], mids, 2 * values[-1] - mids[-1]]


def _plot(policies, phases, xs, ys, scores, counts):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, FuncFormatter

    m, n = len(policies), len(phases)
    # Reserve room for policy names. Keep the same physical cell scale on all
    # PDF pages and on the full-height PNG.
    margin, top, bottom = 1.77, 0.35, 1.05
    cell = min(1.7, (DOUBLE - margin - 0.12) / n)
    fig = Figure(figsize=(margin + cell * n + 0.12, top + cell * m + bottom))
    width, height = fig.get_size_inches()
    fig.subplots_adjust(
        left=margin / width,
        right=1 - 0.12 / width,
        bottom=bottom / height,
        top=1 - top / height,
        hspace=0.13,
        wspace=0.13,
    )
    axes = fig.subplots(m, n, squeeze=False)
    steps = np.r_[np.diff(xs), np.diff(ys)]
    spacing = steps.min() if steps.size else 0.1
    x_edges, y_edges = _edges(xs, spacing), _edges(ys, spacing)
    for i, method in enumerate(policies):
        for j, phase in enumerate(phases):
            ax = axes[i, j]
            values = np.ma.masked_invalid(scores[i, j])
            mesh = ax.pcolormesh(
                x_edges,
                y_edges,
                values,
                cmap="viridis",
                vmin=0,
                vmax=1,
                linewidth=0.25,
                edgecolors="white",
            )
            ax.set_aspect("equal")
            for axis, ticks in [(ax.xaxis, xs), (ax.yaxis, ys)]:
                shown = np.unique([ticks[0], ticks[np.argmin(abs(ticks))], ticks[-1]])
                axis.set_major_locator(FixedLocator(shown))
                axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.tick_params(
                pad=2,
                length=2.5,
                labelsize=9,
                bottom=i == m - 1,
                left=j == 0,
                labelbottom=i == m - 1,
                labelleft=j == 0,
            )
            for s in ax.spines.values():
                s.set_visible(True)
            if i == 0:
                ax.text(
                    0.5,
                    1.05,
                    phase.replace("_", " ").capitalize(),
                    ha="center",
                    va="bottom",
                    transform=ax.transAxes,
                )
            if j == 0:
                fig.text(
                    0.06 / width,
                    1 - (top + cell * (i + 0.5)) / height,
                    fill(method, width=12),
                    ha="left",
                    va="center",
                    fontsize=9,
                )
            # Blank cells denote missing data, never failed recovery.
            for q, p in np.argwhere(counts[i, j] == 0):
                ax.plot(xs[p], ys[q], "x", color="#435364", ms=6, mew=1.2)
            if 0 in xs and 0 in ys and counts[i, j, ys == 0, xs == 0].item():
                ax.plot(0, 0, "o", mfc="none", mec="white", mew=2.3, ms=6)
                ax.plot(0, 0, "o", mfc="none", mec="black", mew=0.9, ms=6)

    fig.text((margin + n * cell / 2) / width, 0.67 / height, r"$\Delta v_x$ (m/s)", ha="center")
    fig.text(
        1.14 / width,
        (bottom + m * cell / 2) / height,
        r"$\Delta v_y$ (m/s)",
        rotation=90,
        ha="center",
        va="center",
    )
    fig.text(0.06 / width, 0.39 / height, "Success", ha="left", va="center")
    bar = fig.add_axes((1.06 / width, 0.32 / height, 1 - 1.42 / width, 0.14 / height))
    fig.colorbar(mesh, cax=bar, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
    return fig


def recovery_map(stem: Path, rows):
    """Average repeated trials within each cell. Return PNG, PDF paths."""
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import PdfPages

    policies, phases, xs, ys, scores, counts = _grid(rows)
    png, pdf = Path(f"{stem}.png"), Path(f"{stem}.pdf")
    with mpl.rc_context({"text.usetex": False}), paper_style():
        fig = _plot(policies, phases, xs, ys, scores, counts)
        with atomic(png) as path:
            fig.savefig(path, dpi=220)
        with atomic(pdf) as path, PdfPages(path) as pages:
            if len(policies) <= 4:
                pages.savefig(fig)
            else:
                groups = np.array_split(np.arange(len(policies)), (len(policies) + 3) // 4)
                for indices in groups:
                    keep = slice(indices[0], indices[-1] + 1)
                    page = _plot(policies[keep], phases, xs, ys, scores[keep], counts[keep])
                    pages.savefig(page)
                    page.clear()
        fig.clear()
    return png, pdf
