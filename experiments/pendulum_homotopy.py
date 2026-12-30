"""Reconstruct and draw the original smooth lift for one verified pendulum window.

Run 'reconstruct' once for numerical work. 'plot' only reads the frozen reconstruction.
Both commands are independent of student fitting and tracking.
"""

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from experiments.boundary import store
from rechunk.io import atomic, encode, read_json, sha256, write_csv, write_json, write_text

ROOT = Path("results/pendulum-homotopy")
SOURCE = Path("runs/boundary-full")
B = 64
START = 7
SHARD = "limits/d3c3s3/a00"


def archived(source):
    meta = read_json(source / "manifest.json")
    task, receipt = store.ready(source, meta, SHARD)
    if (
        meta["experiment"] != "pendulum-boundary"
        or meta["profile"] != "full"
        or task["spec"]["tag"] != "d3c3s3"
        or task["spec"]["protocol"] != "recorded"
        or task["spec"]["gravity_offset"] != 0
        or "records.jsonl.gz" not in receipt["files"]
    ):
        raise ValueError("Expected the verified exact-dynamics D=C=S=3 study")
    bank = read_json(source / "prepare/bank.json")
    anchor = bank["starts"][START]
    selected = [
        r
        for r in store.records(source / SHARD)
        if r["horizon"] == B
        and (r["kind"] == "window" or (r["method"] == "lift" and r["start"] == START))
    ]
    window, record = selected
    if not (
        record["valid"]
        and record["model_valid"]
        and record["first"]
        and record["diagnostics"]["branch"] == "lift"
        and record["diagnostics"]["target_drift"] == [0, 0]
        and all(
            anchor[k] == record[k]
            for k in ("start", "time", "episode_id", "query", "radius", "anchor")
        )
        and record["recorded"] == record["target"] == window["target"]
        and record["actual"][0] == anchor["query"]
        and window["expert_states"][-1] == window["target"]
    ):
        raise ValueError("Expected a complete lift to the fixed, recorded target")
    t, i = anchor["time"], anchor["episode"]
    with np.load(source / "prepare/d3.npz", allow_pickle=False) as data:
        if not (
            data["train_ids"][i] == anchor["episode_id"]
            and np.array_equal(data["x"][i, t : t + B + 1], window["expert_states"])
            and np.array_equal(data["u"][i, t : t + B], window["expert"])
        ):
            raise ValueError("Expert window differs from the original demonstration")
    provenance = {
        "source": str(source),
        "manifest_sha256": sha256(source / "manifest.json"),
        "shard": SHARD,
        "receipt": receipt["checksum"],
        "start": START,
        "episode_id": record["episode_id"],
        "step": t,
        "B": B,
        "radius_tau": record["radius"],
        "solver": meta["cfg"]["solver"],
        "method": record["method"],
        "archived_accepted_s": [0.0]
        + [v["end"] for v in record["diagnostics"]["trace"] if v["accepted"]],
    }
    return window, record, provenance


def reconstruct(source, out):
    """Force solver output at each s. Never blend endpoint actions or trajectories."""
    from experiments.boundary.methods import Window, model
    from experiments.boundary.solver_path import System
    from rechunk.geometry import Options
    from rechunk.geometry.continuation import continuation
    from rechunk.recovery.pendulum import DT

    if out.resolve().is_relative_to(source.resolve()) or out.exists():
        raise FileExistsError("Choose a fresh output directory outside the experiment")
    window, record, info = archived(source)
    x = np.asarray(window["expert_states"], float)
    u = np.asarray(window["expert"], float)
    q = np.asarray(record["query"], float)
    opts = Options(**info["solver"])
    dyn = model()
    w = Window(dyn, x[0], u, x[-1], S=3.0, options=opts)
    if np.any(w.drift):
        raise ValueError("Expected a fixed terminal state throughout the lift")
    system = System(w, w.anchor, q, w.U, "lift")
    grid = np.linspace(0.0, 1.0, 101)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        continuation(system, grid)
        s = np.array([a["s"] for a in system.samples])
        actions = np.stack([a["u"] for a in system.samples])
        if not np.array_equal(s, grid) or actions.shape != (len(s), B, 1):
            raise ValueError("Missing or repeated continuation sample")
        starts = x[0] + s[:, None] * (q - x[0])
        states = dyn.path(starts, actions)
        terminal = (states[:, -1] - x[-1]) / dyn.scale
        residual = np.max(abs(terminal), axis=1)
        peaks = np.max(abs(actions), axis=(1, 2))
        ref_x = np.asarray(record["actual"])
        ref_u = np.asarray(record["actions"])
        du = float(np.max(abs(actions[-1] - ref_u)))
        dx = np.max(abs(states[-1] - ref_x), axis=0)
        if (
            not np.isfinite(actions).all()
            or not np.isfinite(states).all()
            or np.max(peaks) > dyn.limit
            or np.max(residual) > opts.endpoint_tol
            or not np.allclose(states[0], x, rtol=0, atol=1e-12)
            or not np.allclose(actions[0], u, rtol=0, atol=1e-14)
            or not np.allclose(states[-1, 0], q, rtol=0, atol=1e-14)
        ):
            raise ArithmeticError("Invalid lift reconstructions")
        # A guard on gross discrepancies with the archived adaptive run, not a
        # global error guarantee inferred from local tolerances.
        if du > 1e-3 or np.max(dx / dyn.scale) > 1e-3:
            raise ArithmeticError(f"Different branch from the saved lift? dU={du}, dX={dx}")

    info.update(
        dt=DT,
        torque_limit=dyn.limit,
        requested_samples=len(s),
        reconstructed_steps=system.log["accepted_steps"],
        reconstructed_rejections=system.log["rejected_steps"],
        max_scaled_terminal_inf=float(np.max(residual)),
        max_terminal_absolute=np.max(abs(states[:, -1] - x[-1]), axis=0).tolist(),
        final_torque_max_abs_vs_saved=du,
        final_trajectory_max_abs_vs_saved=dx.tolist(),
        expert_start=x[0].tolist(),
        perturbed_start=q.tolist(),
        target=x[-1].tolist(),
        generator_sha256=sha256(Path(__file__)),
    )
    out.mkdir(parents=True, exist_ok=False)
    with atomic(out / "lift.npz") as tmp:
        np.savez_compressed(
            tmp,
            s=s,
            states=states,
            actions=actions[:, :, 0],
            archived_states=ref_x,
            archived_actions=ref_u[:, 0],
            target=x[-1],
        )
    info["data_sha256"] = sha256(out / "lift.npz")
    write_csv(
        out / "checks.csv",
        [
            {
                "s": v,
                "start_angle": states[i, 0, 0],
                "start_omega": states[i, 0, 1],
                "terminal_scaled_inf": residual[i],
                "maximum_absolute_torque": peaks[i],
            }
            for i, v in enumerate(s)
        ],
    )
    write_json(out / "reconstruction.json", info)
    print(info)


def load(out):
    info = read_json(out / "reconstruction.json")
    if info["data_sha256"] != sha256(out / "lift.npz"):
        raise ValueError("Reconstruction has changed")
    with np.load(out / "lift.npz", allow_pickle=False) as a:
        return a["s"], a["states"], a["actions"], a["target"]


# Ordered, hue-shifted ramp. The outer paths also use distinct line styles.
COLORS = ("#184e9c", "#4d65ac", "#815da3", "#aa4a85", "#c63b57", "#c54b0d")
SLICES = (0, 20, 40, 60, 80, 100)


def _arrow(ax, xy, k, color):
    return ax.annotate(
        "",
        xy=xy[k + 1],
        xytext=xy[k - 1],
        arrowprops={
            "arrowstyle": "-|>",
            "mutation_scale": 16,
            "color": color,
            "lw": 1.15,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=10,
    )


def _keys(fig, ax, s, movie=False):
    from matplotlib.lines import Line2D

    items = [
        Line2D(
            [], [], lw=2.2, color=color, linestyle="--" if i == 0 else "-", label=rf"$s={s[i]:g}$"
        )
        for i, color in zip(SLICES, COLORS, strict=True)
    ]
    if movie:
        items = [items[0], items[-1]]
        items[0].set_label("Expert")
        items[1].set_label("Correction")
        items.append(Line2D([], [], lw=2.5, color="#007366", label="Lift"))
    fig.legend(
        handles=items,
        loc="upper center",
        bbox_to_anchor=(0.39 if movie else 0.526, 0.999),
        ncol=len(items),
        handlelength=1.75,
        columnspacing=1.28,
        handletextpad=0.45,
        borderaxespad=0.45,
    )
    ax.set_axisbelow(True)
    ax.grid(color="#e1e5eb", lw=0.58)
    ax.tick_params(length=3, pad=4)
    for spine in ax.spines.values():
        spine.set_color("#4a5460")


def movie_frames(fig, ax, out, s, x):
    """Animate only s. Each frame draws the entire solved trajectory."""
    from matplotlib.animation import FFMpegWriter

    color = "#007366"
    (line,) = ax.plot([], [], color=color, lw=2.6, zorder=8)
    (start,) = ax.plot([], [], "o", color=color, ms=7.8, mec="white", mew=0.8, zorder=11)
    display = fig.text(0.895, 0.956, "", ha="right", va="center", size=12, color=color)
    moving = _arrow(ax, x[0], 27, color)
    writer = FFMpegWriter(
        fps=16,
        codec="libx264",
        extra_args=[
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-threads",
            "1",
        ],
    )
    with atomic(out / "pendulum-lift.mp4") as tmp, writer.saving(fig, str(tmp), dpi=200):
        for i in [0] * 12 + list(range(len(s))) + [len(s) - 1] * 19:
            line.set_data(*x[i].T)
            start.set_data(*x[i, :1].T)
            moving.xy = x[i, 28]
            moving.set_position(x[i, 26])
            display.set_text(rf"$s = {s[i]:.2f}$")
            writer.grab_frame()


def phase_plot(out, s, x, target, movie=False):
    import matplotlib.pyplot as plt

    from rechunk import figure_style as style

    fig, ax = plt.subplots(figsize=(style.DOUBLE, 4.5 if movie else 4.35))
    fig.subplots_adjust(left=0.119, right=0.972, top=0.877, bottom=0.15)
    _keys(fig, ax, s, movie)
    ax.set(
        xlim=(-1.16, 1.43),
        ylim=(-2.33, 3.8),
        xticks=np.arange(-1, 1.26, 0.5),
        yticks=range(-2, 4),
        xlabel=r"Angle $\theta$ (rad)",
        ylabel=r"Angular velocity $\omega$ (rad/s)",
    )
    # Each cross-section connects the same physical time in different lifts.
    for k in range(0, B, 8):
        ax.plot(
            *x[:, k].T,
            ls="--" if k == 0 else ":",
            lw=1 if k == 0 else 0.9,
            color="#566578" if k == 0 else "#8490a2",
            zorder=1,
        )
    for i, color in zip(SLICES, COLORS, strict=True):
        edge = i in (0, 100)
        if movie and not edge:
            color = "#bac5d2"
        ax.plot(
            *x[i].T,
            color=color,
            lw=(1.65 if edge else 0.8) if movie else (2.15 if edge else 1.35),
            linestyle=(0, (4, 1.6)) if i == 0 else "solid",
            zorder=5 if edge else 3,
            solid_capstyle="round",
        )
        ax.plot(
            *x[i, 0],
            marker="o",
            ms=6.9 if edge else 5.2,
            mec="white",
            mew=0.8,
            mfc=color,
            zorder=10,
        )
        if edge:
            _arrow(ax, x[i], 27, color)
            _arrow(ax, x[i], 46, color)

    ink = "#162940"
    ax.plot(*target, marker="D", color=ink, ms=7.1, mec="white", mew=0.8, zorder=12)
    for xy, label, shift, color, side in [
        (x[0, 0], "Expert start", (9, 0), COLORS[0], "left"),
        (x[-1, 0], "Perturbed start", (9, 0), COLORS[-1], "left"),
        (target, "Shared target", (1, -16), ink, "right"),
    ]:
        ax.annotate(
            label,
            xy,
            xytext=shift,
            textcoords="offset points",
            va="center",
            ha=side,
            fontsize=10,
            color=color,
        )
    if movie:
        movie_frames(fig, ax, out, s, x)
    else:
        style.save_figure(fig, out, "phase-portrait", dpi=300)
    plt.close(fig)


def torque_plot(out, s, x, u):
    import matplotlib.pyplot as plt

    from rechunk import figure_style as style

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(style.DOUBLE, 3.4))
    fig.subplots_adjust(left=0.104, right=0.982, top=0.842, bottom=0.185, wspace=0.105)
    for j, ax in enumerate(axes):
        if j == 0:
            _keys(fig, ax, s)
            ax.set(
                xticks=[-1, -0.5, 0, 0.5, 1],
                xlabel=r"Angle $\theta$ (rad)",
                ylabel=r"Torque $u$",
                xlim=(-1.15, 1.38),
            )
        else:
            ax.set_axisbelow(True)
            ax.grid(color="#e1e5eb", lw=0.58)
            ax.set(
                xticks=range(-2, 4), xlabel=r"Angular velocity $\omega$ (rad/s)", xlim=(-2.2, 3.75)
            )
        ax.set(ylim=(-3.42, 3.42), yticks=range(-3, 4))
        for lim in (-3, 3):
            ax.axhline(lim, color="#758091", lw=0.85, ls="--")
        for i, col in zip(SLICES, COLORS, strict=True):
            # One marker per commanded torque at its pre-action state. Straight
            # segments show ordering only, with no assigned torque at x_B.
            ax.plot(
                x[i, :-1, j],
                u[i],
                color=col,
                linewidth=1.3 if i in (0, 100) else 0.85,
                ls="--" if i == 0 else "-",
                marker="o",
                ms=2.1,
                mew=0,
                zorder=5 if i in (0, 100) else 3,
            )
            ax.plot(x[i, 0, j], u[i, 0], "o", color=col, ms=5.1, mec="white", mew=0.7, zorder=8)
    style.save_figure(fig, out, "torque-projections", dpi=300)
    plt.close(fig)


def interactive(out, template, s, x, u, target):
    # Round only the browser data. The numerical archive is float64.
    payload = encode({"s": s.round(2), "x": x.round(9), "u": u.round(9), "target": target.round(9)})
    fragment = template.read_text().replace("LIFT_DATA", payload)
    if len(fragment.encode()) > 1_000_000:
        raise ValueError("Unexpectedly large interactive plot")
    write_text(out / "pendulum-lift.html", fragment)
    shell = template.with_suffix(".page.html").read_text()
    write_text(out / "explore.html", shell.replace("<!-- PHASE_PORTRAIT -->", fragment))


def draw(out, paper, movie):
    from rechunk import figure_style as style

    s, x, u, target = load(out)
    with style.export_mode(paper), style.paper_style():
        phase_plot(out, s, x, target)
        torque_plot(out, s, x, u)
        if movie:
            import matplotlib as mpl

            with mpl.rc_context({"animation.ffmpeg_path": os.environ.get("FFMPEG", "ffmpeg")}):
                phase_plot(out, s, x, target, movie=True)
    interactive(out, Path(__file__).with_suffix(".html"), s, x, u, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["reconstruct", "plot"])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument(
        "--movie", action="store_true", help="Also write MP4 with FFmpeg during plot"
    )
    args = parser.parse_args()
    if args.stage == "reconstruct":
        reconstruct(args.source, args.out)
    else:
        draw(args.out, args.paper, args.movie)


if __name__ == "__main__":
    main()
