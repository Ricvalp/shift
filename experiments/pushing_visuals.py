"""Render the saved Experiment 1B policy and exact-dynamics correction labels.

Run with python -m experiments.pushing_visuals. Requires numpy, pycairo,
matplotlib and ffmpeg (or imageio-ffmpeg). No policy or simulator is run.
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cairo
import numpy as np

from rechunk.figure_style import DOUBLE, export_mode, paper_style, save_figure
from rechunk.io import atomic, digest, read_json, sha256, write_json

ROOT = Path("runs/pushing-full")
OUTPUT = Path("results/pushing-1b")
DRAW = 1  # Zero-based nominal draw, chosen for a successful, sustained finish.
W, H, FPS = 1920, 1080, 60
SPEED = 0.5
INK, TEAL, ORANGE = "#152C47", "#007F91", "#D04A19"
BLUE, GREEN, MUTED = "#1557B9", "#007751", "#50637A"
TAU = 2 * math.pi


@dataclass
class Segment:
    id: int
    start: int
    source: str
    xy: np.ndarray  # Nine pusher positions in mm, including query and endpoint.


def load(run):
    """Read archived arrays and recover the physical pusher paths from velocities."""
    manifest = read_json(run / "manifest.json")
    cfg = manifest["cfg"]
    if manifest["experiment"] != "pushing" or (cfg["K"], cfg["B"], cfg["H"]) != (4, 8, 16):
        raise ValueError("This illustration requires the Experiment 1B 4/8/16 protocol")
    exact = run / "exact"
    base_record = read_json(run / "base/DONE.json")
    stages = {"base": base_record, "exact": read_json(exact / "DONE.json")}
    if stages["exact"]["parents"] != {"base": base_record["checksum"]}:
        raise ValueError("The reference and exact dynamics run are from different stages")
    hashes = {}
    for key in (
        "base/data.npz",
        "exact/motion/lift-accepted-id96.npz",
        "exact/students/rechunk/eval-0.npz",
        "exact/candidates.jsonl",
        "exact/physical.csv",
        "exact/students/rechunk/cohort.json",
    ):
        stage, name = key.split("/", 1)
        hashes[key] = sha256(run / key)
        if hashes[key] != stages[stage]["files"][name]:
            raise ValueError(f"Receipt mismatch for {key}")
    with np.load(run / "base/data.npz") as bank:
        expert, goal = bank["x"][0], bank["goal"]
    with np.load(exact / "students/rechunk/eval-0.npz") as test:
        frames = test["x"][DRAW]
        np.testing.assert_array_equal(test["goal"], goal)
    with np.load(exact / "motion/lift-accepted-id96.npz") as demo:
        dt = float(demo["dt"])
        body = demo["centers"] * 1000, float(demo["radius"]) * 1000
        tool = float(demo["pusher_radius"]) * 1000
        i = demo["labels"].tolist().index("Realized")
        check = demo["states"][i, cfg["K"] : cfg["K"] + cfg["B"] + 1, :2]
    if len(frames) != len(expert) or not np.isfinite(frames).all():
        raise ValueError("Incomplete nominal trajectory")
    np.testing.assert_array_equal(frames[0], expert[0])
    xy = expert[:, :2] * 1000
    segments = []
    rejected = []
    with (exact / "candidates.jsonl").open() as stream:
        for record in map(json.loads, stream):
            v = record["value"]
            if v["method"] != "lift":
                continue
            if digest(v) != record["hash"]:
                raise ValueError(f"Damaged label {record['id']}")
            if not v["accepted"]:
                rejected.append(v["id"])
                continue
            q = v["time"] + cfg["K"]
            # The tool is kinematic. Each stored command is an applied velocity
            # over dt seconds. The appended expert suffix is outside the correction.
            u = np.asarray(v["actions"][: cfg["B"]])
            start = np.asarray(v["query"][:2])
            pos = np.vstack((start, start + dt * u.cumsum(axis=0)))
            if v["id"] == 96:
                np.testing.assert_allclose(pos, check, atol=1e-12, rtol=0)
            segments.append(Segment(v["id"], q, v["condition"], 1000 * pos))
    cohort = read_json(exact / "students/rechunk/cohort.json")
    if sorted(s.id for s in segments) != cohort["ids"] or not segments:
        raise ValueError("Overlay differs from exact ReCHUNK training set")
    end_errors = [np.linalg.norm(s.xy[-1] - xy[s.start + cfg["B"]]) for s in segments]
    with (exact / "physical.csv").open() as f:
        errors = {
            int(z["id"]): float(z["end_error"])
            for z in csv.DictReader(f)
            if z["method"] == "lift" and z["accepted"] == "True"
        }
    if (
        set(errors) != set(cohort["ids"])
        or not np.isfinite(list(errors.values())).all()
        or not np.isfinite(end_errors).all()
        or max(end_errors) > 1e-6
        or max(errors.values()) > cfg["solver"]["endpoint_tol"]
    ):
        raise ValueError("Failed to verify the archived correction endpoints")
    pos, angle = pose_errors(frames, goal)
    hits = (pos <= 20) & (angle <= 0.15)
    if not hits[-1]:
        raise ValueError("The chosen rollout did not finish in the goal")
    info = dict(
        run=str(run),
        seed=manifest["seed"],
        sources=hashes,
        draw=DRAW,
        dt=dt,
        first_success=int(np.argmax(hits)),
        final_position_mm=float(pos[-1]),
        final_angle_rad=float(angle[-1]),
        playback_speed=SPEED,
        successful_through_end=bool(hits[np.argmax(hits) :].all()),
        accepted=len(segments),
        excluded=rejected,
        max_endpoint_xy_mm=max(end_errors),
        max_scaled_state_error=max(errors.values()),
    )
    return frames, goal, dt, body, tool, xy, segments, info


def pose_errors(states, goal):
    d = states[..., 2:5] - goal
    return np.linalg.norm(d[..., :2], axis=-1) * 1000, abs(
        np.arctan2(np.sin(d[..., 2]), np.cos(d[..., 2]))
    )


def outline(centers, radius):
    """Exposed circular arcs of the nine overlapping disks, in perimeter order."""
    arcs = []
    for c in centers:
        angles = []
        for v in centers - c:
            dist = math.hypot(*v)
            if 0 < dist < 2 * radius:
                a = math.atan2(v[1], v[0])
                b = math.acos(dist / (2 * radius))
                angles.extend(((a - b) % TAU, (a + b) % TAU))
        angles.sort()
        for lo, hi in zip(angles, angles[1:] + [angles[0] + TAU]):
            mid = (lo + hi) / 2
            pt = c + radius * np.array([math.cos(mid), math.sin(mid)])
            if np.linalg.norm(centers - pt, axis=1).min() >= radius - 1e-8:
                arcs.append((*c, radius, lo, hi))

    def point(a, end):
        phi = a[4 if end else 3]
        return a[0] + radius * math.cos(phi), a[1] + radius * math.sin(phi)

    path = [arcs.pop()]
    while arcs:
        target = point(path[-1], True)
        i = min(range(len(arcs)), key=lambda j: math.dist(target, point(arcs[j], False)))
        if math.dist(target, point(arcs[i], False)) > 1e-7:
            raise ValueError("Broken T perimeter")
        path.append(arcs.pop(i))
    if math.dist(point(path[-1], True), point(path[0], False)) > 1e-7:
        raise ValueError("Unclosed T perimeter")
    return path


def rgb(color):
    return tuple(bytes.fromhex(color[1:])[i] / 255 for i in range(3))


def ink(c, color, alpha=1):
    c.set_source_rgba(*rgb(color), alpha)


def text(c, x, y, string, size, color=INK, bold=False, align=0):
    c.select_font_face("Noto Sans", cairo.FONT_SLANT_NORMAL, int(bold))
    c.set_font_size(size)
    ink(c, color)
    c.move_to(x - align * c.text_extents(string).x_advance, y)
    c.show_text(string)


def line(c, points, width, color, opacity=1):
    c.new_path()
    for x, y in points:
        c.line_to(x, y)
    ink(c, color, opacity)
    c.set_line_width(width)
    c.stroke()


def shape(c, x, y, theta, arcs):
    c.save()
    c.translate(x, y)
    c.rotate(theta)
    c.new_path()
    for a in arcs:
        c.arc(*a)
    c.close_path()
    c.restore()


def fill_object(c, path, light, dark, edge, radius):
    # The faces use the exact circular perimeter. Highlights stay inside it.
    x, y, theta, arcs = path
    for incline, opacity in ((4.0, 0.05), (2.5, 0.08), (1.3, 0.11)):
        shape(c, x, y - incline, theta, arcs)
        ink(c, INK, opacity)
        c.fill()
    shape(c, *path)
    g = cairo.LinearGradient(x - radius * 0.55, y + radius, x + radius * 0.7, y - radius)
    g.add_color_stop_rgb(0, *rgb(light))
    g.add_color_stop_rgb(1, *rgb(dark))
    c.set_source(g)
    c.fill_preserve()
    c.save()
    c.clip_preserve()
    ink(c, "#FFFFFF", 0.32)
    c.set_line_width(5)
    c.stroke()
    c.restore()
    shape(c, *path)
    ink(c, edge)
    c.set_line_width(1.05)
    c.stroke()


def draw_frame(state, history, t, duration, goal, arcs, tool):
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(surface)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    ink(c, "#FCFDFE")
    c.paint()
    pos, angle = pose_errors(state, goal)
    done = pos <= 20 and angle <= 0.15
    # Positions on the table use one isotropic scale and a fixed camera.
    c.save()
    c.translate(909, 492)
    c.scale(2.62, -2.62)
    for x in range(-325, 376, 25):
        for y in range(-150, 151, 25):
            c.new_sub_path()
            c.arc(x, y, 0.69, 0, TAU)
    ink(c, "#CBD6E1", 0.8)
    c.fill()
    target = goal[0] * 1000, goal[1] * 1000, goal[2], arcs
    shape(c, *target)
    ink(c, "#DCF4E9")
    c.fill_preserve()
    c.save()
    c.clip()
    for x in range(-20, 480, 6):
        line(c, [(x, -200), (x + 230, 200)], 0.46, GREEN, 0.21)
    c.restore()
    shape(c, *target)
    ink(c, GREEN)
    c.set_line_width(4.2 if done else 1.35)
    c.set_dash([] if done else [4.5, 3.2])
    c.stroke()
    c.set_dash([])
    # Short fading trail for the pusher, never an expert trajectory.
    for j in range(1, len(history)):
        line(c, history[j - 1 : j + 1, :2] * 1000, 1.5, BLUE, 0.55 * j / len(history))
    block = state[2] * 1000, state[3] * 1000, state[4], arcs
    fill_object(c, block, "#FFB545", "#EE6028", "#B53F16", 132)
    x, y = state[:2] * 1000
    fill_object(c, (x, y, 0, [(0, 0, tool, 0, TAU)]), "#459AFA", "#1244B2", "#103987", tool)
    c.arc(x, y, 4.1, 0, TAU)
    ink(c, "#FFFFFF")
    c.fill()
    c.restore()

    # A short legend and the two physical goal tests, outside the work area.
    for x, col, label in (
        (86, BLUE, "Pusher"),
        (303, "#ED7226", "T block"),
        (523, GREEN, "Goal pose"),
    ):
        ink(c, col)
        if col == GREEN:
            c.set_line_width(3)
            c.set_dash([5, 5])
            c.rectangle(x, 49, 28, 23)
            c.stroke()
            c.set_dash([])
        else:
            c.arc(x + 14, 60, 13, 0, TAU)
            c.fill()
        text(c, x + 47, 72, label, 32)
    text(c, 1833, 72, f"{t:.2f} s    /    {duration:.2f} s       {SPEED:g}×", 31, MUTED, align=1)
    line(c, [(88, 929), (1832, 929)], 4, "#E4EBF3")
    line(c, [(88, 929), (88 + 1744 * t / duration, 929)], 5, BLUE)
    text(c, 87, 1008, "Position error", 32, MUTED)
    text(c, 335, 1009, f"{pos:.1f} mm", 36, bold=True)
    text(c, 691, 1008, "Angle error", 32, MUTED)
    text(c, 908, 1009, f"{angle:.3f} rad", 36, bold=True)
    text(
        c, 1833, 1009, "At goal" if done else "Outside goal", 36, GREEN if done else MUTED, True, 1
    )
    if done:
        line(c, [(1635, 995), (1647, 1007), (1671, 981)], 6, GREEN)
    return surface


def encode(out, frames, goal, dt, body, tool):
    arcs = outline(*body)
    stride = round(FPS * dt / SPEED)
    if not math.isclose(stride * SPEED / FPS, dt):
        raise ValueError("Choose a frame rate preserving all recorded poses")
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
    with atomic(out / "policy.mp4") as tmp:
        cmd = [
            exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr0",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for n in range((len(frames) - 1) * stride + 1):
                j, step = divmod(n, stride)
                # The recorded angles are unwrapped. Only interpolate for video playback.
                s = (
                    frames[j]
                    if not step
                    else frames[j] + step / stride * (frames[j + 1] - frames[j])
                )
                tail = np.vstack((frames[max(0, j - 17) : j + 1], s))
                frame = draw_frame(
                    s, tail, n / stride * dt, (len(frames) - 1) * dt, goal, arcs, tool
                )
                if n == 0:
                    for _ in range(FPS // 2):
                        enc.stdin.write(frame.get_data())
                enc.stdin.write(frame.get_data())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("Video encoding failed")


def plot_paths(out, xy, segments, paper=False):
    """Use the same spatial units and undistorted aspect ratio in all views."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    starts = sorted({s.start for s in segments})
    groups = [[s for s in segments if s.start == q] for q in starts]
    if len(groups) != 6:
        raise ValueError("The plate uses the six full-run query times")

    def layers(ax, expert, group, overview):
        width = 2.2 if overview else 2.0
        for s in group:
            ax.plot(
                *s.xy.T,
                color=TEAL,
                lw=0.58 if overview else 0.72,
                solid_capstyle="round",
                alpha=0.52 if overview else 0.59,
            )
        ax.plot(*expert.T, c=INK, lw=width, solid_capstyle="round", zorder=3)
        ax.scatter(
            *np.stack([s.xy[0] for s in group]).T,
            s=5 if overview else 11,
            ec="white",
            lw=0.32,
            c=TEAL,
            zorder=4,
        )
        endpoints = {s.start: s.xy[-1] for s in group}
        ax.scatter(
            *np.stack(list(endpoints.values())).T,
            s=19 if overview else 25,
            marker="D",
            ec="white",
            lw=0.65,
            c=ORANGE,
            zorder=5,
        )
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_color("#6A7E90")
            spine.set_linewidth(0.72)
        ax.tick_params(color="#6A7E90", length=3, width=0.7, pad=3)
        ax.grid(axis="y", color="#E1E9EB", lw=0.55)
        ax.set_axisbelow(True)

    with export_mode(paper), paper_style():
        fig = plt.figure(figsize=(DOUBLE, 5.96))
        top = fig.add_axes([0.102, 0.733, 0.873, 0.214])
        layers(top, xy, segments, True)
        top.set(
            xlim=(-270, 192), ylim=(2, 98), xticks=np.arange(-250, 151, 50), yticks=[20, 40, 60, 80]
        )
        for k in (3, 70):
            top.annotate(
                "",
                xy=xy[k + 1],
                xytext=xy[k - 1],
                arrowprops=dict(
                    arrowstyle="-|>", color=INK, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=11
                ),
            )
        for letter, group in zip("abcdef", groups):
            q = group[0].start
            x, y = xy[q + 3]
            ytext = y + (21 if letter in "abcde" else -21)
            top.annotate(
                f"({letter})",
                xy=(x, y + np.sign(ytext - y) * 7),
                xytext=(x, ytext),
                fontsize=9,
                color=INK,
                va="center",
                ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.7, color="#8193A2"),
            )
        keys = [
            Line2D([], [], lw=2.2, color=INK, label="Demonstration"),
            Line2D([], [], lw=0.9, color=TEAL, label="Correction"),
            Line2D([], [], lw=0, color=TEAL, marker="o", markersize=3.5, label="Correction start"),
            Line2D([], [], lw=0, color=ORANGE, marker="D", markersize=4, label="Rejoin"),
        ]
        fig.legend(
            handles=keys,
            loc="upper center",
            ncol=4,
            bbox_to_anchor=(0.526, 0.998),
            handlelength=1.7,
            handletextpad=0.5,
            columnspacing=1.2,
        )
        for i, group in enumerate(groups):
            q = group[0].start
            letter = "abcdef"[i]
            col, row = i % 2, i // 2
            ax = fig.add_axes([0.102 + 0.477 * col, 0.091 + (2 - row) * 0.214, 0.40, 0.162])
            layers(ax, xy[q : q + 9], group, False)
            x0 = (xy[q, 0] + xy[q + 8, 0]) / 2
            y = np.stack([s.xy[:, 1] for s in group])
            y0 = (y.min() + y.max()) / 2
            ax.set(xlim=(x0 - 45, x0 + 45), ylim=(y0 - 16, y0 + 16))
            ax.set_xticks(np.arange(math.ceil((x0 - 42) / 20) * 20, x0 + 43, 20))
            ax.set_yticks(np.arange(math.ceil((y0 - 13) / 10) * 10, y0 + 14, 10))
            ax.text(
                0.035,
                0.96,
                f"({letter})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                color=INK,
            )
        fig.text(0.53, 0.014, "Pusher x (mm)", ha="center")
        fig.text(0.025, 0.515, "Pusher y (mm)", ha="center", va="center", rotation=90)
        save_figure(fig, out, "corrections")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--paper", action="store_true", help="Use the project LaTeX font checks")
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()
    frames, goal, dt, body, tool, xy, segments, info = load(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_paths(args.out, xy, segments, args.paper)
    if not args.skip_video:
        encode(args.out, frames, goal, dt, body, tool)
    write_json(args.out / "sources.json", info)


if __name__ == "__main__":
    main()
