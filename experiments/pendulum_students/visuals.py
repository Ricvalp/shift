"""Outcome-independent selections and playback from verified evaluation archives."""

from collections import defaultdict

import numpy as np

from rechunk import figure_style as style
from rechunk.io import read_json, write_csv
from rechunk.recovery.gallery import write_gallery

from .analysis import name

_LABELS = {
    "historical": "Archived BC",
    "base": "BC",
    "continued": "Continued BC",
    "shooting": "Shooting",
    "direct": "Direct",
    "lift": "Lift",
    "constrained": "Bounded lift",
    "duplicate": "Duplicate",
    "copied": "Copied",
}


def _series(records, diagnostic):
    """Select settings, never episodes or policies by a performance statistic."""
    if diagnostic:
        n = max((t["count"] for t in records if t["arm"] != "historical"), default=8)
        yield (
            f"diagnostic-n{n}",
            [t for t in records if t["arm"] == "historical" or t["count"] == n],
        )
        return
    for single in (True, False):
        group = [t for t in records if (t["H"] == 1) == single]
        if not group:
            continue
        # A single-action fit is shared between blocks. BC controls in either
        # study are shared between pools, and have B=0 in the design ledger.
        first = min(
            group,
            key=lambda t: (
                not t["B"],
                -(t["B"] or (0 if single else t["H"])),
                -t["K"],
                t["pool"] != "natural",
            ),
        )
        h, k, b, pool = (first[field] for field in ("H", "K", "B", "pool"))
        yield (
            f"h{h}-k{k}-b{b}-{pool}",
            [
                t
                for t in group
                if t["H"] == h and t["K"] == k and (not t["B"] or (t["B"], t["pool"]) == (b, pool))
            ],
        )


def _cases(bank):
    """Freeze episode 0 and the positive corner of the local balance grid."""
    requests = [
        {"role": "clean", "episode": 0},
        {
            "role": "perturbed",
            "episode": 0,
            "time": min(bank["anchors"]),
            "radius": max(bank["radii"]),
        },
    ]
    if bank["split"] == "diagnostic":
        requests.append({"role": "probe", "dtheta": 0.08, "domega": 0.4})
    selected = []
    for query in requests:
        matches = [c for c in bank["cases"] if all(c[k] == v for k, v in query.items())]
        if len(matches) != 1:
            raise ValueError(f"Expected a single playback case for {query}")
        selected.append(matches[0])
    return selected


def _panels(group, diagnostic, role):
    """At most four students beside the expert. Never fill gaps from another seed."""
    scratch = [t for t in group if t["arm"] != "historical"]
    seed = min(t["seed"] for t in ([t for t in scratch if t["B"]] or scratch or group))
    by_seed = [t for t in group if t["arm"] == "historical" or t["seed"] == seed]
    if diagnostic:
        return sorted(by_seed, key=lambda t: (t["arm"] != "historical", t["updates"]))
    contrast = "continued" if role == "clean" else "shooting"
    order = ("base", contrast, "lift", "constrained", *_LABELS)
    return sorted(by_seed, key=lambda t: order.index(t["arm"]))[:4]


def _label(t):
    return f"{t['updates']} updates" if t["pool"] == "diagnostic" else _LABELS[t["arm"]]


def _movies(root, dest, bank, groups, logger):
    from .evaluation import paths

    cases = _cases(bank)
    diagnostic = bank["split"] == "diagnostic"
    selected = {}
    audit = []
    requests = defaultdict(set)
    for stem, group in groups:
        for c in cases:
            clip = f"{stem}-{c['role']}"
            panels = _panels(group, diagnostic, c["role"])
            selected[clip] = (c, panels)
            for path in ["bank", *(t["name"] for t in panels)]:
                requests[path].add(c["case"])

    # Each paths.npz contains the full evaluation split. Load it once per
    # policy and copy only selected slices to avoid retaining the whole split.
    states = {}
    for folder, ids in requests.items():
        for i, (x, _) in paths(root / folder, sorted(ids)).items():
            c = bank["cases"][i]
            if (
                i != c["case"]
                or x.shape != (c["steps"] + 1, 2)
                or not np.array_equal(x[0], [c["theta"], c["omega"]])
            ):
                raise ValueError(f"Misaligned playback in {folder}, case {i}")
            states[folder, i] = x.copy()

    clips = []
    for clip, (case, panels) in selected.items():
        i = case["case"]
        tracks = {"Expert": states["bank", i]}
        for t in panels:
            fallback = bool(t["B"] and read_json(root / t["model"] / "fit.json")["fallback"])
            label = _label(t) + (" (BC fallback)" if fallback else "")
            if label in tracks:
                raise ValueError("Duplicate policy in playback")
            tracks[label] = states[t["name"], i]
            audit.append(
                {
                    "clip": clip,
                    "panel": label,
                    "task": t["name"],
                    "policy": name(t),
                    "seed": t["seed"],
                    "fallback": fallback,
                    "case": i,
                    "episode": case["episode"],
                    "role": case["role"],
                    "time": case["time"],
                    "radius": case["radius"],
                    "dtheta": case["dtheta"],
                    "domega": case["domega"],
                }
            )
        phase = {
            "clean": "Clean reset",
            "probe": "Balance probe",
            "perturbed": f"Offset {case['radius']:g}τ at step {case['time']}",
        }[case["role"]]
        logger.movie(clip, tracks, dt=bank["dt"], phases=[phase] * (case["steps"] + 1))
        clips.append(dest / "motion" / f"{clip}.npz")
    write_csv(dest / "displays.csv", audit)
    write_gallery(dest, dest / "motion.html", clips)


def _plot(dest, logger, stem, categories, series, axes):
    """Dodge markers within each category so equal values, including zero, remain visible."""
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, len(axes), figsize=(style.DOUBLE, 3.2), squeeze=False)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.19, top=0.77, wspace=0.37)
    symbols = ("o", "s", "d", "v", "^", "P")
    colors = ("#283d54", "#885592", "#ad3b1a", "#975000", "#165da7", "#007358")
    for ax, (key, ylabel) in zip(panels[0], axes, strict=True):
        x = np.arange(len(categories))
        for i, (label, values) in enumerate(series):
            y = np.array([v[key] for v in values], dtype=float)
            if not np.all(np.isfinite(y)):
                raise ValueError(f"Invalid {key} in {label}")
            offset = (i - (len(series) - 1) / 2) * 0.163
            ax.plot(
                x + offset,
                y,
                linestyle="none",
                marker=symbols[i],
                markersize=4.8,
                markeredgewidth=0.8,
                color=colors[i],
                label=label,
            )
        ax.set_xticks(x, categories)
        ax.set_xlim(-0.52, len(categories) - 0.48)
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce1e7", linewidth=0.65)
        if key in ("hold", "occupancy"):
            ax.set(ylim=(-5, 105), yticks=range(0, 101, 25), xlabel=r"Perturbation radius / $\tau$")
        else:
            ax.set_ylim(bottom=-0.04 * ax.get_ylim()[1])
            ax.set_xlabel("State distribution")
    fig.legend(
        *panels[0, 0].get_legend_handles_labels(), loc="upper center", ncol=min(3, len(series))
    )
    try:
        style.save_figure(fig, dest, stem)
    finally:
        plt.close(fig)
    logger.figure(stem, dest / f"{stem}.png")


def _figures(root, dest, bank, groups, summary, logger):
    indexed = {(r["policy"], r["scope"]): r for r in summary}
    radii = [0, *bank["radii"]]
    scopes = ["anchor", *(f"radius-{r:g}" for r in bank["radii"])]
    for stem, group in groups:
        by_policy = defaultdict(list)
        for t in sorted(
            group, key=lambda r: (list(_LABELS).index(r["arm"]), r["updates"], r["seed"])
        ):
            by_policy[name(t)].append(t)
        curves, errors = [], []
        for policy, tasks in list(by_policy.items())[:6]:
            rows = [indexed[policy, scope] for scope in scopes]
            label = _label(tasks[0])
            if rows[0]["fallbacks"]:
                label += "*"
            if not rows[0]["complete"]:
                label += f" (n={len(tasks)})"
            curves.append(
                (
                    label,
                    [{"occupancy": 100 * r["occupancy"], "hold": 100 * r["hold"]} for r in rows],
                )
            )
            if bank["split"] == "diagnostic":
                data = [read_json(root / t["name"] / "diagnostics.json") for t in tasks]
                errors.append(
                    (
                        label,
                        [
                            {"rmse": np.mean([d[key + "_rmse"] for d in data])}
                            for key in ("train", "val", "clean_expert", "clean", "perturbed")
                        ],
                    )
                )
        _plot(
            dest,
            logger,
            f"recovery-{stem}",
            [f"{r:g}" for r in radii],
            curves,
            [("occupancy", r"Upright occupancy ($\%$)"), ("hold", r"Final hold ($\%$)")],
        )
        if errors:
            _plot(
                dest,
                logger,
                f"torque-{stem}",
                ["Train", "Validation", "Clean expert", "Clean BC", "Perturbed BC"],
                errors,
                [("rmse", "Torque RMSE")],
            )


def draw(root, dest, cfg, bank, records, summary, logger, paper):
    """Visualize saved expert and student rollouts. No simulation or inference."""
    if cfg["split"] != bank["split"] or not records:
        raise ValueError("Expected verified evaluations on the indicated split")
    groups = list(_series(records, cfg["split"] == "diagnostic"))
    with style.export_mode(paper), style.paper_style():
        _figures(root, dest, bank, groups, summary, logger)
    _movies(root, dest, bank, groups, logger)
