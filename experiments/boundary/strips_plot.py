"""Saved physical trajectories and reachability boundaries in the phase plane."""

import math

import numpy as np

from rechunk import figure_style


def draw(out, strip, paths, stem):
    """Show physical motion alongside the strip and same-time samples.

    Both panels use the recorded unwrapped angular representative. For a
    split plot the comparison samples in the right panel are taken at B/2.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    horizon = strip["B"]
    step = strip["commands"]
    split = step < horizon
    regions = [("forward", "#30343B", "-", "Forward")]
    if split:
        regions.append(("backward", "#8B385B", "--", "Inverse"))
    count = len(regions) + len(paths) + 2
    key_inches = 0.21 * math.ceil(count / 3) + 0.10
    height = 3.08 + key_inches
    fig, (phase, zoom) = plt.subplots(1, 2, figsize=(figure_style.DOUBLE, height))
    fig.subplots_adjust(
        left=0.105, right=0.97, top=0.91, bottom=(key_inches + 0.53) / height, wspace=0.34
    )
    colors = ("#16669B", "#B74B00", "#167451", "#693C86", "#895D02", "#047586")
    keys = ("Lift", "Direct", "Constrained", "Shared", "Combined", "Unchanged")
    strokes = ("-", "--", "-.", ":", (0, (5, 2, 1, 2)), (0, (2, 1)))
    markers = ("o", "s", "^", "D", "v", "p")
    try:
        for axis in (phase, zoom):
            axis.set_xlabel(r"$\theta$ (rad)")
            axis.set_ylabel(r"$\omega$ (rad/s)", labelpad=2)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(5))
        zoom.text(0.0, 1.035, rf"$k={step}$", transform=zoom.transAxes)
        phase.text(0.0, 1.035, rf"$B={horizon},\ C={strip['cap']:g}$", transform=phase.transAxes)
        for key, color, ls, name in regions:
            curve = np.vstack((strip[key + "_L"], strip[key + "_R"][::-1]))
            for axis in (phase, zoom):
                axis.plot(
                    *curve.T,
                    lw=1.6,
                    color=color,
                    ls=ls,
                    label=name,
                    marker="." if np.ptp(curve[:, 0]) == 0 else None,
                )
        for j, (name, values) in enumerate(paths.items()):
            xy = np.asarray(values, dtype=float)
            if xy.shape != (horizon + 1, 2) or not np.isfinite(xy).all():
                raise ValueError(f"Expected B+1 finite states for {name}")
            i = keys.index(name) if name in keys else j % len(colors)
            color = colors[i]
            phase.plot(*xy.T, color=color, ls=strokes[i], zorder=3)
            if split:
                # The arrowhead lands at the middle state in forward time.
                tail = xy[max(0, step - max(1, step // 6))]
                if not np.array_equal(tail, xy[step]):
                    phase.annotate(
                        "",
                        xy=xy[step],
                        xytext=tail,
                        zorder=4,
                        arrowprops=dict(
                            arrowstyle="-|>",
                            color=color,
                            lw=1.6,
                            mutation_scale=11,
                            shrinkA=0,
                            shrinkB=0,
                        ),
                    )
            style = dict(marker=markers[i], color=color, markerfacecolor="white", markersize=5)
            zoom.plot(*xy[step], ls="none", zorder=4, **style)
            # One key links the full path and its sample in the strip panel.
            phase.plot([], [], ls=strokes[i], label=name.replace("_", " "), **style)
        phase.plot(
            *strip["query"],
            ls="none",
            marker="X",
            color="black",
            ms=7,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label="Query",
            zorder=5,
        )
        for axis in [phase] if split else [phase, zoom]:
            axis.plot(
                *strip["target"],
                ls="none",
                marker="*",
                color="black",
                ms=11,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label="Target",
                zorder=5,
            )
        for axis in (phase, zoom):
            axis.margins(x=0.08, y=0.08)
        handles, labels = phase.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncols=3,
            borderaxespad=0.2,
            handletextpad=0.5,
            columnspacing=1.1,
        )
        figure_style.save_figure(fig, out, stem)
    finally:
        plt.close(fig)
