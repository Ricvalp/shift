"""Plot saved results and replay synchronized task-space motion. No simulation."""

from collections import Counter

import numpy as np

from rechunk import figure_style
from rechunk.io import write_csv
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.pendulum import DT

from . import analysis, design, history, strips_plot

STYLE = [
    ("#16669B", "o", "-"),
    ("#B74B00", "s", "--"),
    ("#167451", "^", "-."),
    ("#693C86", "D", ":"),
]
METHODS = ("lift", "direct", "constrained", "shared", "combined")
LABELS = {
    "lift": "Lift",
    "direct": "Direct",
    "constrained": "Constrained",
    "shared": "Shared",
    "combined": "Combined",
    "unchanged": "Unchanged",
    "shooting": "Shooting",
}


def _curves(out, series, stem):
    import matplotlib.pyplot as plt

    series = [(label, vals) for label, vals in series if vals]
    if not series:
        return
    for field in ("recovered", "useful"):
        if any(r[field] is None for label, rr in series for r in rr):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(figure_style.DOUBLE, 3.05), sharey=True)
        for ax, x, label in zip(
            axes, ("horizon", "radius"), (r"Horizon $B$", r"Radius $/\tau$"), strict=True
        ):
            ticks = set()
            for i, (tag, rr) in enumerate(series):
                c, m, ls = STYLE[i % len(STYLE)]
                by = analysis.groups(rr, x)
                v = sorted(by)
                ticks.update(t[0] for t in v)
                rate = [100 * np.mean([r[field] for r in by[k]]) for k in v]
                counts = [len(by[k]) for k in v]
                n = (
                    str(min(counts))
                    if max(counts) == min(counts)
                    else f"{min(counts)}-{max(counts)}"
                )
                ax.plot(
                    [k[0] for k in v],
                    rate,
                    label=tag,
                    color=c,
                    marker=m,
                    ls=ls,
                    markerfacecolor="white",
                    markersize=4.5,
                )
            # Matched curves have identical denominators. Print counts once
            # outside the axes, away from measured points.
            ax.text(
                0.5,
                1.045,
                rf"$n={n}$",
                fontsize=9,
                ha="center",
                va="bottom",
                transform=ax.transAxes,
            )
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(ticks), [f"{t:g}" for t in sorted(ticks)])
            ax.set(ylim=(-4, 104), xlabel=label)
        axes[0].set_ylabel(("Recovery" if field == "recovered" else "Useful recovery") + r" ($\%$)")
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="upper center", ncols=min(4, len(series))
        )
        fig.subplots_adjust(left=0.105, right=0.98, top=0.74, bottom=0.19, wspace=0.14)
        figure_style.save_figure(fig, out, stem + "-" + field)
        plt.close(fig)


def _anchors(out, series, stem):
    import matplotlib.pyplot as plt

    maps = [{(r["start"], r["horizon"]): r for r in rr} for label, rr in series]
    keys = sorted(maps[0].keys() & maps[1].keys())
    if not keys:
        return
    stats = []
    for table in maps:
        grouped = analysis.groups([table[k] for k in keys], "anchor")
        stats.append(
            [
                100
                * np.mean(
                    [
                        any(r["recovered"] for r in ss)
                        for ss in analysis.groups(rr, "start").values()
                    ]
                )
                for anchor, rr in sorted(grouped.items())
            ]
        )
    fig, ax = plt.subplots(figsize=(figure_style.SINGLE, 3.15))
    ax.plot([0, 100], [0, 100], color="#555555", ls="--", lw=1)
    sizes = Counter(zip(*stats, strict=True))
    for (x, y), n in sizes.items():
        ax.scatter(x, y, s=28 * n, facecolor="#D2E9F7", edgecolor="#15649B")
        if n > 1:
            ax.text(x, y, str(n), ha="center", va="center", fontsize=9)
    for which, (label, _) in zip((ax.set_xlabel, ax.set_ylabel), series, strict=True):
        which(label + r" ($\%$)")
    ax.set(
        aspect="equal",
        xlim=(-13, 113),
        ylim=(-13, 113),
        xticks=[0, 25, 50, 75, 100],
        yticks=[0, 25, 50, 75, 100],
    )
    fig.subplots_adjust(left=0.235, right=0.96, bottom=0.2, top=0.97)
    figure_style.save_figure(fig, out, stem)
    plt.close(fig)


def _torque(out, cmd, cap, stem):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(figure_style.DOUBLE, 2.7))
    for i, (name, values) in enumerate(cmd.items()):
        c, m, ls = STYLE[i % len(STYLE)]
        u = np.asarray(values).ravel()
        ax.stairs(u, np.arange(len(u) + 1), baseline=None, color=c, ls=ls, label=name)
    ax.axhline(cap, color="#333333", lw=1.1, ls="--")
    ax.axhline(-cap, color="#333333", lw=1.1, ls="--")
    ax.set(xlabel="Chunk step", ylabel="Torque", ylim=(-cap * 1.14, cap * 1.14))
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=len(cmd))
    fig.subplots_adjust(top=0.8, left=0.11, right=0.98, bottom=0.21)
    figure_style.save_figure(fig, out, stem)
    plt.close(fig)


def _movie(logger, row, name, states):
    t, h = row["time"], row["horizon"]
    # Pause on the expert state and jump to q on the next displayed frame.
    # The display clock includes the single inserted transition.
    past = states[: t + 1]
    tracks = {"Expert": states[t : t + h + 1], "Unchanged": row["unchanged"]}
    if "predicted" in row and "-" in name.split("-s")[0]:
        tracks["Predicted"] = row["predicted"]
    tracks["Realized"] = row["actual"]
    tracks = {k: np.vstack([past, v]) for k, v in tracks.items()}
    phases = (
        ["Expert"] * len(past) + ["Perturbation"] + [f"Step {j} / {h}" for j in range(1, h + 1)]
    )
    logger.movie(
        name,
        tracks,
        dt=DT,
        phases=phases,
        comparison=("Predicted", "Realized") if "Predicted" in tracks else None,
    )


def draw(root, out, rows, bank, strips, motion, logger, paper):
    archive = {}
    records = []

    def demo(tag, start):
        D = design.cell(tag.split("-")[0]).D
        if D not in archive:
            archive[D] = history.load_arrays(root / "prepare" / f"d{D:g}.npz")
        s = bank["starts"][start]
        return archive[D]["x"][s["episode"]], archive[D]["u"][s["episode"]]

    rates = analysis.groups(rows, "cell", "method")
    with figure_style.export_mode(paper), figure_style.paper_style():
        for tag, new in (("collection", "d2.5c3s3"), ("capacity", "d3c4s3")):
            first = ("$D=3$" if tag == "collection" else "$C=3$", rates["d3c3s3", "lift"])
            second = ("$D=2.5$" if tag == "collection" else "$C=4$", rates[new, "lift"])
            if first[1] and second[1]:

                def keys(rr):
                    return {(r["start"], r["horizon"]) for r in rr}

                common = keys(first[1]) & keys(second[1])
                paired = [
                    (name, [r for r in rr if (r["start"], r["horizon"]) in common])
                    for name, rr in [first, second]
                ]
                _curves(out, paired, tag)
                _anchors(out, paired, tag + "-anchors")
        for name in design.PRIMARY:
            series = [
                (LABELS[m], rates[name, m]) for m in ("lift", "shared", "constrained", "combined")
            ]
            if all(rr for label, rr in series):
                common = set.intersection(
                    *[{(r["start"], r["horizon"]) for r in rr} for label, rr in series]
                )
                _curves(
                    out,
                    [
                        (label, [r for r in rr if (r["start"], r["horizon"]) in common])
                        for label, rr in series
                    ],
                    "boundary-" + name,
                )
        for (tag, j, h), strip in strips.items():
            traces = {}
            x, u = demo(tag, j)
            t = bank["starts"][j]["time"]
            controls = {"Expert": u[t : t + h]}
            for m in ("unchanged", "lift", "direct", "constrained", "shared", "combined"):
                r = motion.get((tag, j, h, m))
                if r and "actual" in r:
                    traces[LABELS[m]] = r["actual"]
                    if m in ("direct", "lift", "combined"):
                        controls[LABELS[m]] = r["actions"]
                    records.append(
                        dict(
                            kind="strip",
                            cell=tag,
                            start=j,
                            horizon=h,
                            method=m,
                            model_valid=r["model_valid"],
                            valid=r["valid"],
                        )
                    )
            stem = f"{tag}-s{j}-h{h}"
            strips_plot.draw(out, strip, traces, "strip-" + stem)
            if len(controls) > 1:
                _torque(out, controls, strip["cap"], "torque-" + stem)
    for (tag, j, h, m), r in sorted(motion.items()):
        if h != 64 or "actual" not in r:
            continue
        # Fixed display order. Show the first returned sequence, even if
        # rejected. Physical audit quality never enters this choice.
        if tag in design.PRIMARY:
            order = ("direct", "lift", "shooting", "unchanged")
        elif tag == "d3c3s3-replay-g+5":
            order = ("direct", "shared", "lift", "constrained")
        else:
            continue
        first = next((k for k in order if "actual" in motion.get((tag, j, h, k), {})), None)
        if m not in (first, "combined"):
            continue
        stem = f"{tag}-s{j}-h{h}-{m}-" + ("accepted" if r["model_valid"] else "rejected")
        _movie(logger, r, stem, demo(tag, j)[0])
        records.append(
            dict(
                kind="movie",
                cell=tag,
                start=j,
                horizon=h,
                method=m,
                model_valid=r["model_valid"],
                valid=r["valid"],
            )
        )
    clips = sorted((out / "motion").glob("*.npz"))
    if clips:
        write_gallery(out, out / "motion.html", clips)
    write_csv(out / "displays.csv", records)
