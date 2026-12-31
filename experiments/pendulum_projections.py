"""One expert swing and all of its verified B=64 constrained PATCH labels.

Read archived states and commands only. Run from the repository root with
python -m experiments.pendulum_projections --paper
to reproduce the three column-width plots and the comparison sheet.
"""

import argparse
import base64
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.boundary import store
from rechunk.figure_style import SINGLE, export_mode, paper_style, save_figure
from rechunk.io import digest, encode, read_json, sha256, write_csv, write_json, write_text

ROOT = Path("runs/boundary-full")
OUT = Path("results/paper/pendulum")
B = 64
CELL = "d3c3s3"
# Palette of paper/figures/pushing-corrections.pdf (experiments.paper_figures).
INK, EXPERT, QUERY, CORRECTION = "#233347", "#2076A8", "#AF591B", "#26755C"
VIEWS = ("torque-angle", "angle-angular-velocity", "torque-angular-velocity")


@dataclass
class Segment:
    start: int
    time: int
    state: np.ndarray
    torque: np.ndarray


def read_episode(root, episode_id):
    """Match the saved physical audits to the original expert and its query bank."""
    meta = read_json(root / "manifest.json")
    if meta["profile"] != "full" or meta["experiment"] != "pendulum-boundary":
        raise ValueError("Expected the archived full pendulum boundary study")
    seen = {}
    _, prep = store.ready(root, meta, "prepare", seen)
    if not {"bank.json", "d3.npz"} <= prep["files"].keys():
        raise ValueError("Unverified expert or perturbation bank")
    bank = read_json(root / "prepare/bank.json")
    with np.load(root / "prepare/d3.npz", allow_pickle=False) as data:
        (i,) = np.flatnonzero(data["train_ids"] == episode_id)
        expert = Segment(-1, 0, data["x"][i], data["u"][i, :, 0])
    starts = {s["start"]: s for s in bank["starts"] if s["episode_id"] == episode_id}
    anchors = sorted({s["anchor"] for s in starts.values()})
    attempts, labels = {}, []
    for a in anchors:
        name = f"methods/{CELL}/a{a:02d}"
        task, done = store.ready(root, meta, name, seen)
        spec = task["spec"]
        if (spec["D"], spec["C"], spec["S"], spec["protocol"], spec["gravity_offset"]) != (
            3,
            3,
            3,
            "recorded",
            0,
        ) or "records.jsonl.gz" not in done["files"]:
            raise ValueError(f"Incorrect torque setting or unverified dump for {name}")
        for r in store.records(root / name):
            if r["horizon"] != B or r.get("method") != "constrained":
                continue
            j, t = r["start"], r["time"]
            start = starts[j]
            if (
                j in attempts
                or start["time"] != t
                or start["anchor"] != a
                or r["episode_id"] != episode_id
                or r["restart"] != 0
                or r["first"] != r["model_valid"]
                or start["query"] != r["query"]
                or not np.array_equal(expert.state[t + B], r["recorded"])
            ):
                raise ValueError(f"Unmatched proposal for {j}")
            ok = bool(r["first"] and r["valid"])
            attempts[j] = dict(
                start=j,
                anchor=a,
                time=t,
                target_time=t + B,
                phase=r["phase"],
                radius=r["radius"],
                recovered=ok,
                reason=r["reason"],
                audit=r.get("audit_reason"),
            )
            if not ok:
                continue
            x, u = np.asarray(r["actual"]), np.asarray(r["actions"])
            if (
                x.shape != (B + 1, 2)
                or u.shape != (B, 1)
                or not np.isfinite(x).all()
                or not np.isfinite(u).all()
                or abs(u).max() > 3
                or not r["envelope_ok"]
                or r["model_max_speed"] > bank["envelope"]
                or r["winding_change"] != 0
                or max(r["model_miss"], r["end_error"], r["refined_miss"]) > bank["epsilon"]
                or not np.array_equal(x[0], start["query"])
                or not np.allclose(x[-1], expert.state[t + B], atol=4e-6, rtol=0)
            ):
                raise ValueError(f"Unexpected physical trajectory for {j}")
            attempts[j].update(end_error=r["end_error"], refined_miss=r["refined_miss"])
            labels.append(Segment(j, t, x, u[:, 0]))
    if attempts.keys() != starts.keys() or not labels:
        raise ValueError("Missing or empty correction set")
    provenance = dict(
        study=digest(meta),
        receipts={n: r["checksum"] for n, (_, r) in seen.items()},
        episode_id=episode_id,
        method="constrained",
        cell=CELL,
        horizon=B,
        proposals=len(starts),
        recovered=len(labels),
        anchors=len(anchors),
        rejoin_times=sorted({s.time + B for s in labels}),
    )
    return expert, labels, list(attempts.values()), provenance


def project(segment, view):
    """Keep angles unwrapped. Each torque is paired with its pre-action state."""
    if view == "angle-angular-velocity":
        return segment.state
    col = 0 if view == "torque-angle" else 1
    # B+1 states but only B commands. There is no terminal torque to plot.
    return np.column_stack((segment.torque, segment.state[:-1, col]))


def arrows(ax, expert, view):
    """Mark motion along the inner, lower and outer arcs of demonstration 82."""
    times = {
        "torque-angle": (77, 146, 247),
        "angle-angular-velocity": (77, 145, 251),
        "torque-angular-velocity": (65, 125, 230),
    }
    curve = project(expert, view)
    for j in times[view]:
        # Account for the different horizontal and vertical units on paper.
        prev, nxt = ax.transData.transform(curve[[j - 1, j + 1]])
        direction = nxt - prev
        angle = np.degrees(np.arctan2(direction[1], direction[0]))
        ax.plot(
            *curve[j],
            marker=(3, 0, angle - 90),
            ms=6.9,
            mec=EXPERT,
            mfc=EXPERT,
            mew=0.5,
            lw=0,
            zorder=3.5,
        )


def legend(fig, phase, shared):
    from matplotlib.lines import Line2D

    items = [
        Line2D([], [], lw=2, c=EXPERT, label="Expert"),
        Line2D([], [], lw=0.85, c=CORRECTION, label="Correction"),
        Line2D([], [], lw=0, c=QUERY, label="Start", marker="o", ms=3.2),
    ]
    if phase:
        items.append(Line2D([], [], lw=0, c=INK, label="Rejoin", marker="D", ms=3.4))
    fig.legend(
        handles=items,
        loc="upper center",
        ncol=len(items),
        fontsize=10 if shared else 9,
        handlelength=1.8 if shared else 1.2,
        columnspacing=2.3 if shared else 0.92,
        handletextpad=0.4,
        borderaxespad=0,
        borderpad=0.2,
    )


def draw(ax, expert, labels, view, annotate=True):
    phase = view == VIEWS[1]
    for s in labels:
        ax.plot(
            *project(s, view).T,
            color=CORRECTION,
            lw=0.58,
            alpha=0.72,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
    xy = project(expert, view)
    ax.plot(*xy.T, color=EXPERT, lw=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    starts = np.stack([project(s, view)[0] for s in labels])
    ax.scatter(*starts.T, c=QUERY, marker="o", s=5, lw=0, zorder=4)
    if phase:
        joins = sorted({s.time + B for s in labels})
        ax.scatter(*expert.state[joins].T, c=INK, ec="white", lw=0.55, s=13, marker="D", zorder=5)
    states = np.concatenate([expert.state, *(s.state for s in labels)])
    lo = np.minimum(states.min(axis=0) - [0.33, 0.7], [-3.35, -6.5])
    hi = np.maximum(states.max(axis=0) + [0.33, 0.7], [3.35, 6.5])
    angle = (r"Angle $\theta$ (rad)", (lo[0], hi[0]), np.arange(-3, 4))
    velocity = (r"Angular velocity $\omega$ (rad/s)", (lo[1], hi[1]), np.arange(-6, 7, 3))
    torque = (r"Torque $u$", (-3.35, 3.35), np.arange(-3, 4))
    xlabel, xlim, xticks = angle if phase else torque
    ylabel, ylim, yticks = angle if view == VIEWS[0] else velocity
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    ax.set_xlabel(xlabel, labelpad=1.1)
    ax.set_ylabel(ylabel, labelpad=1.6)
    ax.tick_params(length=2.6, width=0.75, pad=2, colors=INK)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
        spine.set_color(INK)
    ax.minorticks_off()
    if annotate:
        arrows(ax, expert, view)


def plot(plt, expert, labels, views, episode):
    height = 2.26
    n = len(views)
    fig = plt.figure(figsize=(n * SINGLE, height))
    for j, view in enumerate(views):
        ax = fig.add_axes(((j + 0.157) / n, 0.175, 0.81 / n, 0.722))
        draw(ax, expert, labels, view, episode == 82)
    legend(fig, VIEWS[1] in views, n > 1)
    return fig


def panel(fig, view, labels, out):
    """Positions for the linked browser overlay, in the same print coordinates."""
    w, h = fig.get_size_inches() * 72
    trans = fig.axes[0].transData
    points = {}
    for s in labels:
        xy = trans.transform(project(s, view)) * (72 / fig.dpi)
        xy[:, 1] = h - xy[:, 1]
        if not ((xy >= 0).all() and (xy <= [w, h]).all()):
            raise ValueError(f"Outside the {view} canvas")
        points[s.start] = xy.round(4)
    png = (out / f"pendulum-{view}.png").read_bytes()
    return dict(
        view=view, width=w, height=h, positions=points, image=base64.b64encode(png).decode("ascii")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--episode", type=int, default=82)
    parser.add_argument("--paper", action="store_true")
    args = parser.parse_args()
    expert, labels, attempts, info = read_episode(args.root, args.episode)
    labels.sort(key=lambda s: (s.time, s.start))
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    panels = []
    with export_mode(args.paper), paper_style():
        from matplotlib import pyplot as plt

        with plt.rc_context({"text.color": INK, "axes.labelcolor": INK, "path.simplify": False}):
            for view in (*VIEWS, "comparison"):
                views = VIEWS if view == "comparison" else (view,)
                fig = plot(plt, expert, labels, views, args.episode)
                save_figure(fig, out, "pendulum-" + view, dpi=240 if len(views) > 1 else 450)
                if len(views) == 1:
                    panels.append(panel(fig, view, labels, out))
                plt.close(fig)
    write_csv(out / "starts.csv", attempts)
    template = Path(__file__).with_suffix(".html")
    paths = [dict(id=s.start, t=s.time, x=s.state, u=s.torque) for s in labels]
    content = encode(dict(info=info, panels=panels, paths=paths))
    write_text(out / "index.html", template.read_text().replace("DATA_JSON", content))
    write_json(
        out / "figure.json",
        dict(info, paper=args.paper, script=sha256(__file__), template=sha256(template)),
    )
    print(
        f"Episode {args.episode}. {len(labels)} verified corrections from {len(attempts)} starts."
    )


if __name__ == "__main__":
    main()
