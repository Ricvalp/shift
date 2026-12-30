"""Show two recorded ReCHUNK corrections. No model, simulator, or tracker calls.

Run from the checkout with Python, numpy, pycairo and ffmpeg on PATH, or set FFMPEG.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cairo
import numpy as np

from rechunk.io import atomic, read_json, sha256, write_json

W, H, FPS = 1920, 1080, 30
ROOT = Path("runs/pendulum-full")
RELAXED = Path("runs/pendulum-torque4")
BG, INK, SOFT, RULE = "#fbfcfe", "#102943", "#51677c", "#d4dfe8"
BLUE, GREEN, GRAY, RED = "#145bd6", "#007e6b", "#758299", "#c63b21"
WHITE, PALE, WARM = "#ffffff", "#e7f0ff", "#ffede7"
PI = math.pi
PACE = (3, 4, 6)  # video frames per sampled state interval in lead-in, A, B
FONT = "Noto Sans"


@dataclass
class Clip:
    number: int
    start: int
    tick: int
    episode: int
    dt: float
    lead: np.ndarray
    expert: np.ndarray
    actual: np.ndarray
    unchanged: np.ndarray
    torque: np.ndarray
    reference: np.ndarray
    inputs: dict

    @property
    def n(self):
        return len(self.torque)


def load(number):
    # Both recordings originate at the same time but use different perturbations.
    folder, stem, j, n = [
        (ROOT / "exact", "lift-accepted-s7-h64", 7, 64),
        (RELAXED, "new-h32-s0", 0, 32),
    ][number - 1]
    inputs = {}

    def verified(base, name):
        path = base / name
        checksum = sha256(path)
        if read_json(base / "DONE.json")["files"][name] != checksum:
            raise ValueError(f"Changed recording {path}")
        inputs[str(path)] = checksum
        return path

    bank = read_json(verified(ROOT / "exact", "bank.json"))
    a = bank["starts"][j]
    t, i = a["time"], a["episode"]
    with np.load(verified(ROOT / "base", "data.npz"), allow_pickle=False) as data:
        if data["train_ids"][i] != a["episode_id"]:
            raise ValueError("Mismatched episode")
        lead = data["x"][i, : t + 1]
        expert = data["x"][i, t : t + n + 1]
        ref = data["u"][i, t : t + n, 0]
    with np.load(verified(folder, f"motion/{stem}.npz"), allow_pickle=False) as z:
        dt = float(z["dt"])
        tracks = dict(zip(z["labels"], z["states"], strict=True))
    actual = tracks["Realized" if number == 1 else "±4 recovery"]
    unchanged = tracks["Unchanged"]
    np.testing.assert_array_equal(expert, tracks["Expert"])
    np.testing.assert_array_equal(actual[0], a["query"])
    np.testing.assert_array_equal(unchanged[0], actual[0])
    with verified(folder, "candidates.jsonl").open() as f:
        entry = next(r for r in map(json.loads, f) if r["id"] == str(j))
    (row,) = [r for r in entry["value"] if r["method"] == "lift" and r["horizon"] == n]
    u = np.asarray(row["actions"])[:, 0]
    if not (
        row["valid"]
        and row["model_valid"]
        and len(u) == n
        and np.max(abs(u)) <= 2 + number
        and (np.max(abs(u)) > 3) == (number == 2)
    ):
        raise ValueError("Expected a physically recovered, correctly bounded sequence")
    diff = actual[-1] - expert[-1]
    miss = np.hypot(math.remainder(diff[0], 2 * PI), diff[1] / math.sqrt(9.81))
    np.testing.assert_allclose(miss, row["end_error"], atol=1e-12)
    if max(miss, row["refined_miss"]) > bank["epsilon"]:
        raise ValueError("Endpoint audit failed")
    return Clip(number, j, t, a["episode_id"], dt, lead, expert, actual, unchanged, u, ref, inputs)


def sample(series, k, dt):
    """Cubic Hermite interpolation for display between recorded states."""
    i = int(k)
    if k == i or i >= len(series) - 1:
        return series[i]
    q0, w0 = series[i]
    q1, w1 = series[i + 1]
    z = k - i
    d = q1 - q0
    a = 3 * d - dt * (2 * w0 + w1)
    b = -2 * d + dt * (w0 + w1)
    return (q0 + z * (dt * w0 + z * (a + z * b)), w0 + z * (2 * a + 3 * z * b) / dt)


def color(c, hexcode, opacity=1):
    c.set_source_rgba(*(int(hexcode[k : k + 2], 16) / 255 for k in (1, 3, 5)), opacity)


def text(c, x, y, content, size=32, ink=INK, bold=False, align="left", max_width=None):
    c.select_font_face(
        "DejaVu Sans"
        if content.startswith(("−", "+")) or content[0].isdigit() and " / " not in content
        else FONT,
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    c.set_font_size(size)
    length = c.text_extents(content).x_advance
    if max_width and length > max_width:
        c.set_font_size(size * max_width / length)
        length = c.text_extents(content).x_advance
    color(c, ink)
    c.move_to(x - length * {"left": 0, "center": 0.5, "right": 1}[align], y)
    c.show_text(content)


def line(c, a, b, ink, w=2, dash=(), alpha=1):
    color(c, ink, alpha)
    c.set_dash(dash)
    c.set_line_width(w)
    c.move_to(*a)
    c.line_to(*b)
    c.stroke()
    c.set_dash([])


def disc(c, p, r, ink, edge=None, lw=2, alpha=1):
    c.new_path()
    c.arc(*p, r, 0, 2 * PI)
    if ink:
        color(c, ink, alpha)
        c.fill_preserve()
    if edge:
        color(c, edge, alpha)
        c.set_line_width(lw)
        c.stroke()
    c.new_path()


def box(c, x, y, w, h, ink, r=0):
    color(c, ink)
    c.new_path()
    if r:
        for i, (cx, cy) in enumerate(
            ((x + w - r, y + r), (x + w - r, y + h - r), (x + r, y + h - r), (x + r, y + r))
        ):
            c.arc(cx, cy, r, (i - 1) * PI / 2, i * PI / 2)
        c.close_path()
    else:
        c.rectangle(x, y, w, h)
    c.fill()


def header(c, clip, phase):
    box(c, 62, 38, 116, 59, INK, 16)
    text(c, 120, 78, f"0{clip.number} / 02", 26, WHITE, True, "center")
    text(c, 202, 80, f"Torque limit  ±{2 + clip.number}", 37, INK, True)
    stages = ("Expert motion", "Perturbation", "Action chunk", "Rejoined")
    for i, x in enumerate((758, 1070, 1375, 1680)):
        active = phase == i
        ink = GREEN if i < phase or (active and phase == 3) else BLUE if active else SOFT
        disc(c, (x, 67), 19, ink if i <= phase else BG, None if i <= phase else RULE, 2)
        text(c, x, 75, str(i + 1), 22, WHITE if i <= phase else SOFT, True, "center")
        text(c, x + 34, 77, stages[i], 27, ink, active)
        if i < 3:
            line(c, (x + 235, 67), (x + 270, 67), RULE, 3)
    line(c, (64, 128), (1856, 128), RULE)
    line(c, (927, 166), (927, 808), RULE)


def point(q, r=378, o=(468, 357)):
    return (o[0] + math.sin(q) * r, o[1] + math.cos(q) * r)


def arc(c, x, y, r, q1, q2, ink, w):
    c.new_path()
    c.arc(x, y, r, PI / 2 - max(q1, q2), PI / 2 - min(q1, q2))
    color(c, ink)
    c.set_line_width(w)
    c.stroke()


def pendulum(c, clip, k, phase):
    pivot = (468, 357)
    for x, label, hue, dash in (
        (68, "Expert", GREEN, [10, 7]),
        (290, "ReCHUNK", BLUE, []),
        (551, "Unchanged actions", GRAY, [3, 7]),
    ):
        line(c, (x, 186), (x + 47, 186), hue, 5, dash)
        text(c, x + 63, 196, label, 28, hue, True)
    arc(c, *pivot, 378, -1.80, 1.80, RULE, 3)
    for deg in range(-100, 101, 5):
        a = math.radians(deg)
        line(
            c,
            point(a, 387),
            point(a, 400 if deg % 15 == 0 else 393),
            RULE,
            3 if deg % 15 == 0 else 2,
        )
    line(c, pivot, (468, 734), RULE, 2, [5, 9])
    xyz = [clip.lead] if phase == 0 else [clip.expert, clip.unchanged, clip.actual]
    angles = [sample(xx, k, clip.dt)[0] for xx in xyz]
    for xx, hue in zip(xyz, (GREEN, GRAY, BLUE)[: len(xyz)], strict=True):
        for j in range(max(0, math.ceil(k) - 12), math.ceil(k)):
            end = min(j + 1, k)
            arc(c, *pivot, 378, xx[j, 0], sample(xx, end, clip.dt)[0], hue, 4)
            disc(c, point(xx[j, 0]), 3.4, hue)
    if phase == 1:
        q0, q1 = angles[0], angles[2]
        arc(c, *pivot, 417, q0, q1, BLUE, 5)
        for q in (q0, q1):
            line(c, point(q, 407), point(q, 427), BLUE, 4)
    if phase > 0:
        line(c, pivot, point(angles[1]), GRAY, 6, [3, 10])
        disc(c, point(angles[1]), 17, WHITE, GRAY, 5)
    line(c, pivot, point(angles[0]), GREEN, 7, [14, 10])
    disc(c, point(angles[0]), 29, WHITE, GREEN, 6)
    if phase > 0:
        line(c, pivot, point(angles[2]), BLUE, 10)
        disc(c, point(angles[2]), 20, BLUE, WHITE, 3)
        disc(c, point(angles[2]), 5, WHITE)
    else:
        disc(c, point(angles[0]), 18, GREEN)
    disc(c, pivot, 24, INK, WHITE, 4)
    disc(c, pivot, 9, WHITE)
    if clip.number == 2 and phase > 0:
        # Magnify the true x,y displacement from the expert bob. The dots
        # are position markers, not magnified copies of the pendulum masses.
        center = (697, 498)
        base = point(angles[0])
        line(c, base, center, "#9ab1c6", 2, [4, 7])
        disc(c, center, 138, WHITE, RULE, 3)
        text(c, center[0], 424, "Bob positions  ×7", 22, SOFT, True, "center")
        origin = (632, 476)
        mapped = [tuple(np.array(origin) + 7 * (np.array(point(a)) - base)) for a in angles]
        arc(
            c,
            origin[0] - 7 * 378 * math.sin(angles[0]),
            origin[1] - 7 * 378 * math.cos(angles[0]),
            7 * 378,
            angles[0] - 0.015,
            angles[0] + 0.068,
            RULE,
            3,
        )
        disc(c, mapped[0], 17, WHITE, GREEN, 5)
        disc(c, mapped[1], 14, WHITE, GRAY, 4)
        disc(c, mapped[2], 10, BLUE, WHITE, 2)


def graph(c, clip, completed):
    x0, x1, y0, y1 = 1050, 1838, 270, 694
    dx = (x1 - x0) / clip.n

    def x(j):
        return x0 + j * dx

    def y(v):
        return (y0 + y1) / 2 - v * (y1 - y0) / 8

    text(c, 990, 197, "Torque", 34, INK, True)
    line(c, (1193, 186), (1237, 186), GREEN, 4, [9, 8])
    text(c, 1251, 195, "Expert", 26, GREEN, True)
    for loc, hue, label in ((1381, BLUE, "Within ±3"), (1611, RED, "Beyond ±3")):
        box(c, loc, 175, 21, 21, hue, 4)
        text(c, loc + 33, 195, label, 26, hue, True)
    box(c, x0, y0, x1 - x0, y1 - y0, WHITE)
    for val in (4, -3):
        box(c, x0, y(val), x1 - x0, y(val - 1) - y(val), WARM)
    for val in [4, 3, 2, 0, -2, -3, -4]:
        threshold = abs(val) == 3
        line(
            c,
            (x0, y(val)),
            (x1, y(val)),
            RED if threshold else "#a5b7c8" if not val else RULE,
            2.7 if threshold else 2,
            [10, 8] if threshold else [],
        )
        text(
            c,
            x0 - 16,
            y(val) + 9,
            ("−" if val < 0 else "+" if val > 0 else "") + str(abs(val)),
            25,
            RED if threshold else SOFT,
            threshold,
            "right",
        )
    for step in (1, *range(clip.n // 8, clip.n + 1, clip.n // 8)):
        xs = x(step - 0.5)
        line(c, (xs, y1 + 4), (xs, y1 + 11), SOFT, 2)
        text(c, xs, y1 + 42, str(step), 24, SOFT, False, "center")
    text(c, (x0 + x1) / 2, 797, "Action chunk step", 30, INK, True, "center")
    for j, u in enumerate(clip.torque[:completed]):
        ink = RED if abs(u) > 3 else BLUE
        box(c, x(j) + 1, min(y(0), y(u)), dx - 2, abs(y(0) - y(u)), ink)
    for v in (3, -3):
        line(c, (x0, y(v)), (x1, y(v)), RED, 2, [9, 8])
    # Held torque is a staircase; a connecting slope would imply unused controls.
    c.new_path()
    for j, val in enumerate(clip.reference):
        if j == 0:
            c.move_to(x(j), y(val))
        c.line_to(x(j), y(val))
        c.line_to(x(j + 1), y(val))
    color(c, WHITE)
    c.set_line_width(7)
    c.stroke_preserve()
    c.set_dash([10, 8])
    c.set_line_width(4)
    color(c, GREEN)
    c.stroke()
    c.set_dash([])
    if completed:
        v = clip.torque[completed - 1]
        xc = x(completed - 0.5)
        line(c, (xc, y0 - 7), (xc, y1 + 4), INK, 2, alpha=0.55)
        disc(c, (xc, y(v)), 9, RED if abs(v) > 3 else BLUE, WHITE, 3)
        disc(c, (xc, y(v)), 10, None, INK, 1.5)
        tag_x = max(x0 + 33, min(x1 - 33, xc))
        box(c, tag_x - 34, y0 - 49, 68, 35, INK, 10)
        text(c, tag_x, y0 - 22, str(completed), 24, WHITE, True, "center")


def signed(v):
    if abs(v) < 0.005:
        return "0.00"
    return ("+" if v > 0 else "−") + f"{abs(v):.2f}"


def draw(clip, phase, k):
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(s)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    color(c, BG)
    c.paint()
    header(c, clip, phase)
    pendulum(c, clip, k, phase)
    step = 0 if phase < 2 else math.ceil(k)
    graph(c, clip, step)
    time = (k if phase == 0 else clip.tick + k) * clip.dt
    if phase == 0:
        da, dw = 0.0, 0.0
        note = f"Episode {clip.episode} begins. The dashed curve previews the expert torque for the {clip.n} steps."
    else:
        q, w = sample(clip.actual, k, clip.dt)
        qe, we = sample(clip.expert, k, clip.dt)
        da, dw = math.degrees(math.remainder(q - qe, 2 * PI)), w - we
        if phase == 1:
            note = "At 0.70 s, the angle and angular velocity change instantly. The green ring marks the expert."
        elif phase == 2:
            note = (
                "Blue follows the correction. Gray repeats the expert actions from the same perturbed state."
                if clip.number == 1
                else "Red bars exceed the original ±3 threshold. This recovery allows torque up to ±4."
            )
        else:
            count = np.count_nonzero(np.abs(clip.torque) > 3)
            peak = np.max(abs(clip.torque))
            note = f"Expert state recovered.   Peak |torque| = {peak:.2f}     ·     {count} of {clip.n} commands exceeded ±3."
    u = clip.torque[step - 1] if step else 0
    box(c, 60, 845, 1800, 134, "#edf2f8", 20)
    for x, caption, value, hue in [
        (100, "EPISODE TIME", f"{time:.2f} s", INK),
        (435, "CHUNK STEP", f"{step} / {clip.n}" if phase else "—", INK),
        (760, "TORQUE", signed(u) if step else "—", RED if abs(u) > 3 else BLUE),
        (1076, "ANGLE VS EXPERT", signed(da) + "°", INK),
        (1412, "ANGULAR VELOCITY VS EXPERT", signed(dw) + " rad/s", INK),
    ]:
        text(c, x, 891, caption, 22, SOFT, True, max_width=407)
        text(c, x, 951, value, 43, hue, True)
    text(c, 960, 1043, note, 31, GREEN if phase == 3 else INK, phase == 3, "center", 1776)
    return s


def timeline(clip):
    yield 0, 0, 16
    for i in range(1, clip.tick * PACE[0] + 1):
        yield 0, i / PACE[0], 1
    yield 0, clip.tick, 11
    yield 1, 0, 76
    pace = PACE[clip.number]
    for i in range(1, clip.n * pace + 1):
        yield 2, i / pace, 1
    yield 3, clip.n, 83


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/pendulum-video"))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    clips = [load(1), load(2)]
    if args.preview:
        for clip in clips:
            for stage, k in [(0, 18), (1, 0), (2, clip.n // 4), (2, clip.n * 3 // 4), (3, clip.n)]:
                draw(clip, stage, k).write_to_png(
                    str(args.out / f"sample-{clip.number}-{stage}-{k}.png")
                )
        return
    encoder = os.getenv("FFMPEG") or shutil.which("ffmpeg")
    if not encoder:
        from imageio_ffmpeg import get_ffmpeg_exe

        encoder = get_ffmpeg_exe()
    dest = args.out / "pendulum-recovery.mp4"
    frames = 0
    catalog = []
    with atomic(dest) as tmp:
        proc = subprocess.Popen(
            [
                encoder,
                "-v",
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
                "veryfast",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            for clip in clips:
                catalog.append(
                    dict(
                        episode=clip.episode,
                        anchor_step=clip.tick,
                        start_id=clip.start,
                        start_seconds=frames / FPS,
                        steps=clip.n,
                        dt=clip.dt,
                        accepted_limit=clip.number + 2,
                        peak_abs=float(np.max(abs(clip.torque))),
                        exceeds_3=(np.flatnonzero(abs(clip.torque) > 3) + 1).tolist(),
                        inputs=clip.inputs,
                    )
                )
                for phase, k, count in timeline(clip):
                    surface = draw(clip, phase, k)
                    for _ in range(count):
                        proc.stdin.write(surface.get_data())
                        frames += 1
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoder failed")
    write_json(
        args.out / "sources.json", dict(clips=catalog, fps=FPS, frames=frames, sha256=sha256(dest))
    )
    print(dest, frames / FPS, "seconds")


if __name__ == "__main__":
    main()
