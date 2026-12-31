"""IVP views from an archived lift and an analytic approach to contact.

python -m experiments.transport_figures --paper
python -m experiments.transport_figures --paper --pendulum-pair
No dynamics, differentiation, fitting or tracking is called by this module.
"""

import argparse
import base64
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments import pendulum_homotopy, pushing_homotopy
from rechunk.figure_style import DOUBLE, SINGLE, export_mode, paper_style, save_figure
from rechunk.io import atomic, encode, read_json, sha256, write_text

OUT = Path("results/paper/transport")
INK = "#233347"
# Follow the blue-to-orange lift in the geometric illustration in Figure 2.
COLORS = ("#265FA9", "#566AA2", "#87607D", "#B85245", "#D35A15")
STOPS = (0, 25, 50, 75, 100)
HEIGHT = 2.14


@dataclass
class Panel:
    name: str
    caption: str
    xlabel: str
    ylabel: str
    xy: np.ndarray
    kind: str  # states, commands, lift
    sections: tuple = ()
    arrow: int | None = None
    limits: dict | None = None


def check_samples(s, x, u, target, scales, info):
    if (
        not np.array_equal(s, np.linspace(0, 1, 101))
        or x.shape != (len(s), info["B"] + 1, len(scales))
        or u.shape[:2] != (len(s), info["B"])
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
        or not np.isfinite(target).all()
        or np.max(np.abs((x[:, -1] - target) / scales)) > info["solver"]["endpoint_tol"]
    ):
        raise ValueError("Missing or invalid fixed-endpoint lift samples")


def pair(a, b):
    return np.stack((a, b), axis=-1)


def pendulum():
    root = pendulum_homotopy.ROOT
    info = read_json(root / "reconstruction.json")
    s, x, u, target = pendulum_homotopy.load(root)
    check_samples(s, x, u, target, [1, np.sqrt(9.81)], info)
    if (info["episode_id"], info["start"], info["B"], info["method"]) != (82, 7, 64, "lift"):
        raise ValueError("Expected the original smooth swing-up lift")
    theta, omega = r"Angle $\theta$ (rad)", r"Angular velocity $\omega$ (rad/s)"
    torque = r"Torque $u$"
    angle_axis = dict(xlim=(-1.13, 1.4), xticks=[-1, -0.5, 0, 0.5, 1])
    speed_axis = dict(xlim=(-2.2, 3.75), xticks=range(-2, 4))
    torque_axis = dict(ylim=(-3.42, 3.42), yticks=range(-3, 4))
    return [
        Panel(
            "phase",
            "Pendulum motion",
            theta,
            omega,
            x,
            "states",
            tuple(range(0, 64, 8)),
            31,
            dict(**angle_axis, ylim=(-2.34, 3.81), yticks=range(-2, 4)),
        ),
        # Coordinates from the same chunk. Index 17 lies in the torque switch.
        Panel(
            "chunk",
            "Two commands in the chunk",
            "First torque $u_0$",
            "Torque $u_{17}$",
            u[:, [0, 17]],
            "lift",
            limits=dict(xticks=[-3, -2, -1], yticks=[1.10, 1.15, 1.20]),
        ),
        # There is no torque sample at the terminal state.
        Panel(
            "angle-torque",
            "Angle and torque",
            theta,
            torque,
            pair(x[:, :-1, 0], u),
            "commands",
            limits=dict(**angle_axis, **torque_axis),
        ),
        Panel(
            "velocity-torque",
            "Angular velocity and torque",
            omega,
            torque,
            pair(x[:, :-1, 1], u),
            "commands",
            limits=dict(**speed_axis, **torque_axis),
        ),
    ]


def approach():
    """Analytic projection for push 8 only. See the derivation in the figure notes.

    The reachable pre-contact states and the metric restricted to (pusher, U)
    are affine and constant, respectively. The last transition is common to
    the whole family. This construction is invalid in general during contact.
    """
    root = pushing_homotopy.SOURCE
    x, u, prefix, label, info = pushing_homotopy.archived(root, 8)
    geom = root / "exact/motion/lift-accepted-id96.npz"
    if sha256(geom) != read_json(root / "exact/DONE.json")["files"]["motion/" + geom.name]:
        raise ValueError("Unverified geometry")
    # Read only fixed task constants from the motion export, no paths from id 96.
    with np.load(geom, allow_pickle=False) as data:
        dt = float(data["dt"])
        contact_x = data["centers"][:, 0].min() - data["radius"] - data["pusher_radius"]
    k, b = info["K"], info["B"]
    cmd = np.asarray(label["actions"][:b])
    start = np.asarray(label["query"])
    # As in Figure 4, velocity commands give the exact pusher polyline.
    path = start[:2] + dt * np.vstack((np.zeros(2), np.cumsum(cmd, axis=0)))
    if (
        info["time"] != 4
        or np.any(x[:-1, 2:])
        or np.any(start[2:])
        or np.min(np.r_[u[:, 0], prefix[:, 0], cmd[:, 0]]) <= 0
        or max(x[-2, 0], path[-2, 0]) >= contact_x
        or label["diagnostics"]["rank"] != 4
        or label["diagnostics"]["projection_path"] != 0
        or label["diagnostics"]["endpoint_error"] > 1e-12
    ):
        raise ValueError("Expected the archived free approach with a common final transition")
    np.testing.assert_allclose(path[-2:], x[-2:, :2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cmd[-1], u[-1], rtol=0, atol=1e-12)

    # Evaluate the affine projections using only the two archived endpoints.
    s = np.linspace(0, 1, 101)[:, None, None]
    xy = 1000 * (x[k:, :2] + s * (path - x[k:, :2]))
    v = 1000 * (u[k:] + s * (cmd - u[k:]))
    px, py, vy = "Pusher $x$ (mm)", "Pusher $y$ (mm)", "Pusher $u_y$ (mm/s)"
    forward = dict(xticks=[-210, -190, -170, -150])
    return [
        Panel("pusher", "Pusher path", px, py, xy, "states", (0, 2, 4, 6), 3, forward),
        Panel(
            "chunk",
            "First velocity command",
            "Pusher $u_{0,y}$ (mm/s)",
            "Pusher $u_{0,x}$ (mm/s)",
            v[:, 0, ::-1],
            "lift",
            limits=dict(xticks=[0, 2, 4, 6, 8, 10], yticks=[167, 168, 169, 170]),
        ),
        Panel(
            "position-command",
            "Forward position and command",
            px,
            vy,
            pair(xy[:, :-1, 0], v[:, :, 1]),
            "commands",
            (0, 2, 4, 6),
            limits=dict(**forward, xlim=(-216, -146), yticks=[0, 2, 4, 6, 8, 10]),
        ),
        Panel(
            "lateral-command",
            "Lateral position and command",
            py,
            vy,
            pair(xy[:, :-1, 1], v[:, :, 1]),
            "commands",
            limits=dict(yticks=[0, 2, 4, 6, 8, 10]),
        ),
    ]


def pushing(root, number):
    dest = root / f"push-{number}"
    info = read_json(dest / "reconstruction.json")
    if info["data_sha256"] != sha256(dest / "lift.npz") or (
        info["proposal"],
        info["seed"],
        info["method"],
        info["B"],
    ) != (number, 3321, "lift", 8):
        raise ValueError("Unexpected planar pushing trace")
    with np.load(dest / "lift.npz", allow_pickle=False) as data:
        s, x, u = data["s"], data["states"], data["actions"]
        check_samples(s, x, u, data["target"], info["state_scale"], info)
    xy = 1000 * x[:, :, :2]
    center = 1000 * x[:, :, 2:4]
    v = 1000 * u
    return [
        Panel(
            "pusher",
            "Pusher path",
            "Pusher $x$ (mm)",
            "Pusher $y$ (mm)",
            xy,
            "states",
            (0, 2, 4, 6),
        ),
        Panel(
            "chunk",
            "First velocity command",
            "Pusher $u_{0,x}$ (mm/s)",
            "Pusher $u_{0,y}$ (mm/s)",
            v[:, 0],
            "lift",
        ),
        Panel(
            "object",
            "T center of mass",
            "T center $x$ (mm)",
            "T center $y$ (mm)",
            center,
            "states",
            (0, 2, 4, 6),
        ),
        Panel(
            "rotation",
            "T rotation",
            r"T angle $\theta$ (rad)",
            r"T angular velocity $\omega$ (rad/s)",
            x[:, :, [4, 7]],
            "states",
            (0, 2, 4, 6),
        ),
    ]


def arrow(ax, path, k, color):
    # Rotate in print coordinates to account for different scales on the two axes.
    p, q = ax.transData.transform(path[[k - 1, k + 1]])
    dx, dy = q - p
    ax.plot(
        *path[k],
        marker=(3, 0, np.degrees(np.arctan2(dy, dx)) - 90),
        ms=6.5,
        mec=color,
        mfc=color,
        mew=0.5,
        lw=0,
        zorder=6,
    )


def marker(ax, xy, color, size, shape="o"):
    ax.plot(*xy, marker=shape, mfc=color, ms=size, mec="white", mew=0.65, lw=0, zorder=7)


def key(ax, lift, *, shared=False):
    from matplotlib.lines import Line2D

    items = []
    for i, c in zip(STOPS, COLORS, strict=True):
        label = {0: r"$U^E$", 100: r"$U^\dagger$"}.get(i, "")
        value = f"{i / 100:g}"
        text = rf"{label} $(s{{=}}{value})$" if label else f"${value}$"
        if shared and not label:
            text = rf"$s={value}$"
        items.append(
            Line2D(
                [],
                [],
                lw=1.6,
                color=c,
                ls="--" if i == 0 and not lift else "-",
                label=text,
                marker="o" if lift else None,
                ms=3,
                mew=0,
            )
        )
    if shared:
        for marker_type, name in (("o", "Start"), ("D", "Rejoin")):
            items.append(Line2D([], [], lw=0, color=INK, marker=marker_type, ms=4, label=name))
        ax.legend(
            handles=items,
            loc="upper center",
            ncol=len(items),
            fontsize=10,
            handlelength=1.6,
            columnspacing=1.25,
            handletextpad=0.45,
            borderpad=0,
            borderaxespad=0.45,
        )
        return
    ax.legend(
        handles=items,
        loc="lower center",
        bbox_to_anchor=(0.428, 1.027),
        ncol=5,
        fontsize=9,
        handlelength=1.0,
        columnspacing=0.70,
        handletextpad=0.32,
        borderpad=0,
        borderaxespad=0,
    )


def draw(ax, panel, *, show_key=True):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap

    xy = panel.xy
    lift = panel.kind == "lift"
    ax.margins(x=0.075, y=0.105)
    ax.set_xlabel(panel.xlabel, labelpad=1.3)
    ax.set_ylabel(panel.ylabel, labelpad=2)
    ax.tick_params(pad=2, length=2.7, colors=INK)
    for spine in ax.spines.values():
        spine.set_color(INK)
    if show_key:
        key(ax, lift)
    if lift:
        # Successive points are projections of chunks, not successive physical steps.
        cmap = LinearSegmentedColormap.from_list("transport", COLORS)
        line = LineCollection(
            np.stack((xy[:-1], xy[1:]), axis=1),
            linewidths=2.35,
            colors=cmap((np.arange(100) + 0.5) / 100),
            capstyle="round",
        )
        ax.add_collection(line)
        ax.autoscale_view()
        for i, c in zip(STOPS, COLORS, strict=True):
            marker(ax, xy[i], c, 6.7 if i in (0, 100) else 5.2)
        ax.set(**(panel.limits or {}))
        arrow(ax, xy, 62, cmap(0.62))
    else:
        for j in panel.sections:
            ax.plot(*xy[:, j].T, c="#8995A5", lw=0.8, ls=(0, (2.5, 2)) if j == 0 else ":", zorder=1)
        for i, c in zip(STOPS, COLORS, strict=True):
            outer = i in (0, 100)
            ax.plot(
                *xy[i].T,
                c=c,
                lw=1.8 if outer else 1.08,
                ls=(0, (3.4, 1.5)) if i == 0 else "-",
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=4 if outer else 2,
            )
            marker(ax, xy[i, 0], c, 5.5 if outer else 4.1)
        ax.set(**(panel.limits or {}))
        if panel.arrow is not None:
            for i, c in [(0, COLORS[0]), (100, COLORS[-1])]:
                arrow(ax, xy[i], panel.arrow, c)
        if panel.kind == "states":
            marker(ax, xy[0, -1], INK, 6.1, "D")


def axes(fig, left=0, bottom=0):
    width, height = fig.get_size_inches()
    return fig.add_axes(
        (
            (left + 0.545) / width,
            (bottom + 0.405) / height,
            (SINGLE - 0.605) / width,
            (HEIGHT - 0.7) / height,
        )
    )


def png(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def pendulum_pair(plt, out):
    """Full text width, with identical angle scales and a single legend."""
    panels = {p.name: p for p in pendulum()}
    fig = plt.figure(figsize=(DOUBLE, HEIGHT + 0.09))
    for left, name in ((0, "phase"), (DOUBLE - SINGLE, "angle-torque")):
        draw(axes(fig, left), panels[name], show_key=False)
    key(fig, lift=False, shared=True)
    save_figure(fig, out, "pendulum-transport")
    plt.close(fig)


def render(plt, out, stem, panels):
    cards = []
    for p in panels:
        fig = plt.figure(figsize=(SINGLE, HEIGHT))
        ax = axes(fig)
        draw(ax, p)
        name = stem + "-" + p.name
        save_figure(fig, out, name, dpi=320)
        w, h = fig.get_size_inches() * 72
        # Include every saved s for the browser. Transform with the final
        # Matplotlib axes so the highlight stays aligned at any zoom.
        xy = ax.transData.transform(p.xy.reshape(-1, 2)) * (72 / fig.dpi)
        xy[:, 1] = h - xy[:, 1]
        cards.append(
            dict(
                name=name,
                title=p.caption,
                kind=p.kind,
                xy=xy.reshape(p.xy.shape).round(3),
                box=[w, h],
                image=png((out / (name + ".png")).read_bytes()),
            )
        )
        plt.close(fig)
    fig = plt.figure(figsize=(2 * SINGLE + 0.25, 2 * HEIGHT + 0.21))
    for j, p in enumerate(panels):
        draw(axes(fig, (j % 2) * (SINGLE + 0.25), (1 - j // 2) * (HEIGHT + 0.21)), p)
    save_figure(fig, out, stem + "-views", dpi=250)
    plt.close(fig)
    return cards


def gallery(out, groups):
    sheets = [out / (key.lower().replace(" ", "-") + "-views.pdf") for key in groups]
    with atomic(out / "views.pdf") as tmp:
        subprocess.run(["pdfunite", *sheets, tmp], check=True)
    figure = Path("paper/figures/lifted_geometry_figure.pdf")
    raw = subprocess.check_output(
        ["pdftoppm", "-scale-to", "1400", "-singlefile", "-png", str(figure)]
    )
    template = Path(__file__).with_suffix(".html").read_text()
    payload = encode(dict(groups=groups, geometry=png(raw)))
    write_text(out / "index.html", template.replace("GALLERY_DATA", payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--traces", type=Path, default=pushing_homotopy.OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--contact", action="store_true", help="Include the two replayed pushes")
    mode.add_argument(
        "--pendulum-pair", action="store_true", help="Only the full-width pendulum PDF and PNG"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with export_mode(args.paper), paper_style():
        from matplotlib import pyplot as plt

        with plt.rc_context({"text.color": INK, "axes.labelcolor": INK, "path.simplify": False}):
            if args.pendulum_pair:
                pendulum_pair(plt, args.out)
                return
            groups = {"Pendulum": render(plt, args.out, "pendulum", pendulum())}
            groups["Push 8"] = render(plt, args.out, "push-8", approach())
            if args.contact:
                for number in pushing_homotopy.EXAMPLES:
                    panels = pushing(args.traces, number)
                    groups[f"Push {number}"] = render(plt, args.out, f"push-{number}", panels)
            gallery(args.out, groups)


if __name__ == "__main__":
    main()
