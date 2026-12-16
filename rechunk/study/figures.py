"""Fixed conventions for recovery maps, exposure controls and paired comparisons."""

import numpy as np
from ..io import atomic, write_text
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


def save(fig, out, name):
    import matplotlib.pyplot as plt

    for ext in ("pdf", "png"):
        with atomic(out / f"{name}.{ext}") as temp:
            fig.savefig(temp, dpi=320, bbox_inches="tight")
    plt.close(fig)


def maps(out, grid, phases, panels, header, name):
    import matplotlib.pyplot as plt

    extent = np.asarray(grid, dtype=float)
    step = np.diff(extent)
    edges = np.r_[
        extent[0] - (step[0] / 2 if len(step) else 0.5),
        extent[:-1] + step / 2,
        extent[-1] + (step[-1] / 2 if len(step) else 0.5),
    ]
    fig, axes = plt.subplots(
        len(phases),
        len(panels),
        figsize=(3 * len(panels), 3 * len(phases) + 0.6),
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(header)
    for j, (title, records, difference) in enumerate(panels):
        # Paired subtraction is done on individual trial outcomes, before averaging.
        vals = mean(mean(mean(records, axis=-1), axis=0), axis=0)
        counts = np.isfinite(records).sum((0, 1, 4))
        for p, phase in enumerate(phases):
            ax = axes[p, j]
            v = vals[p].reshape(len(grid), -1)
            n = counts[p].reshape(v.shape)
            ax.set_facecolor("#dedede")
            im = ax.pcolormesh(
                edges,
                edges,
                np.ma.masked_invalid(v),
                vmin=-1 if difference else 0,
                vmax=1,
                cmap="RdBu" if difference else "viridis",
            )
            for iy, y in enumerate(grid):
                for ix, x in enumerate(grid):
                    value = v[iy, ix]
                    light = abs(value) > 0.55 if difference else value < 0.47
                    text = str(n[iy, ix]) if n[iy, ix] else "×"
                    ax.text(
                        x,
                        y,
                        text,
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if n[iy, ix] and light else "#141414",
                    )
            ax.scatter([0], [0], s=160, facecolors="none", edgecolors="#ef9635", linewidths=1.6)
            ax.set_xticks(grid, labels=[f"{x:g}" for x in grid], fontsize=7)
            ax.set_yticks(grid, labels=[f"{y:g}" for y in grid], fontsize=7)
            ax.set_aspect("equal")
            if p == 0:
                ax.set_title(title, fontsize=10)
            if p == len(phases) - 1:
                ax.set_xlabel("Along motion (radii)", fontsize=9)
                fig.colorbar(
                    im,
                    ax=axes[:, j],
                    location="bottom",
                    shrink=0.8,
                    pad=0.04,
                    label="Difference" if difference else "Recovery probability",
                )
            if j == 0:
                ax.set_ylabel(phase + "\nNormal (radii)", fontsize=9)
    save(fig, out, name)


def figures(out, c, data, arms, tag, fallback):
    import matplotlib.pyplot as plt

    grid, phases = c["grid"], c["phases"]
    header = (
        f"{tag['profile']} · {tag['condition_data']} · 1 policy demo · {tag['N_WM']} WM demos"
        " · requested target offsets · numbers show n · × missing"
    )
    if tag["profile"] == "pilot":
        header = "Preliminary · " + header
    if fallback:
        header += " · * includes BC fallback"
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
                panels.append(("Intersection unavailable", np.full_like(difference, np.nan), True))
            else:
                panels.append(("Lift − direct", difference, True))
            start = f"ReCHUNK-{cond}-{analysis}"
            label = f"{cond} / {analysis} · " + header
            maps(out, grid, phases, panels, label, start)
            maps(
                out,
                grid,
                phases,
                [(title, y[..., arms.index(k)], False) for title, k in controls],
                label,
                start + "-controls",
            )
            mag = np.array([np.hypot(x, y) for y in grid for x in grid])
            fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
            for ax, (metric, title) in zip(
                axes,
                [
                    ("recovery", "Recovery probability"),
                    ("peak", "Peak raw coverage"),
                    ("recovery_s", "Time to recovery (s, successes)"),
                ],
            ):
                for (title_arm, k), color, marker in zip(
                    primary, ["#595959", "#E69F00", "#009E73", "#0072B2", "#CC79A7"], "os^Dv"
                ):
                    values = data[metric][..., arms.index(k)]
                    x = np.unique(mag)
                    # Average directions at a given magnitude, then phases, references, seeds.
                    ys = []
                    for r in x:
                        z = values[:, :, :, mag == r, :]
                        for _ in range(5):
                            z = mean(z, axis=-1)
                        ys.append(z)
                    ax.plot(x, ys, marker=marker, color=color, label=title_arm, linewidth=1.5)
                ax.set(xlabel="Requested offset magnitude (radii)", ylabel=title)
                if metric != "recovery_s":
                    ax.set_ylim(-0.03, 1.03)
                ax.grid(alpha=0.2)
            axes[0].legend(fontsize=8)
            fig.suptitle(
                f"{cond} / {analysis} · "
                + header.split(" · requested")[0]
                + (" · * includes BC fallback" if fallback else "")
            )
            save(fig, out, start + "-magnitude")
