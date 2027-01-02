"""Task-space movies and snapshots from time-aligned states. No dynamics calls.

The array archive stores physical geometry too. Replay remains independent of
model checkpoints, experiment configuration, Torch, and the plant implementation.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..io import atomic
from .maps import recovery_map

__all__ = ["recovery_map", "render"]

# Draw at twice display resolution. A common origin and scale apply to every
# method and every frame, including a forecast that leaves the expert's path.
SIZE = 600
HEADER = 104
FOOTER = 88
INK = "#162b43"
REFERENCE = "#41516a"
PIVOT = "#273748"
TARGET = "#137053"
GHOST = "#dce4ec"
WHITE = "#ffffff"
BLUE = "#1561b3"
ORANGE = "#c04914"
ACCENTS = (BLUE, "#7750aa", "#9d3e67", "#016d80")
PUSHER = "#27364a"


@lru_cache(maxsize=32)
def _font(size, bold):
    # Matplotlib bundles these fonts even on minimal compute nodes.
    fonts = Path(find_spec("matplotlib").origin).parent / "mpl-data" / "fonts" / "ttf"
    return ImageFont.truetype(fonts / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def _text(draw, xy, text, width, size=34, color=INK, bold=False, anchor="mm"):
    font = _font(size, bold)
    if font.getlength(text) > width:
        font = _font(max(1, int(size * width / font.getlength(text))), bold)
    draw.text(xy, text, fill=color, font=font, anchor=anchor)


def _circle(draw, point, radius, fill, outline=None, width=1):
    x, y = point
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill, outline, width)


def _dashes(draw, start, end, color=REFERENCE, width=4):
    a, b = np.asarray(start), np.asarray(end)
    n = max(1, int(np.linalg.norm(b - a) / 22))
    v = (b - a) / n
    for i in range(n):
        draw.line((*a + i * v, *a + (i + 0.60) * v), color, width)


def _dashed_ring(draw, center, radius, color):
    x, y = center
    for t in range(0, 360, 40):
        draw.arc((x - radius, y - radius, x + radius, y + radius), t, t + 23, color, 5)


def _faded(color, strength):
    return tuple(round(255 + (c - 255) * strength) for c in bytes.fromhex(color[1:]))


def _trail(draw, points, color):
    if len(points) > 1:
        draw.line([tuple(p) for p in points], _faded(color, 0.42), 6, joint="curve")
        for p in points[: -1 : max(1, len(points) // 6)]:
            _circle(draw, p, 5, _faded(color, 0.62))


def _pendulum(draw, trail, ref, color):
    c = np.array([SIZE / 2, SIZE / 2])
    r = 238

    def unit(angle):
        # theta=0 hangs down. Increasing angle moves first to the right.
        return np.stack((np.sin(angle), np.cos(angle)), axis=-1)

    _circle(draw, c, r, None, GHOST, 3)
    for t in np.arange(12) * np.pi / 6:
        v = unit(t)
        draw.line((*c + (r + 10) * v, *c + (r + 21) * v), "#a5b6c7", 4)
    _circle(draw, c - [0, r], 42, "#ebf8ee", TARGET, 4)
    _circle(draw, c - [0, r], 7, TARGET)
    angles = trail[:, 0]
    points = c + r * unit(angles)
    p = points[-1]
    _trail(draw, points, color)
    if ref is not None:
        q = c + r * unit(ref[0])
        _dashes(draw, c, q)
        _dashed_ring(draw, q, 30, REFERENCE)
    draw.line((*c, *p), color, 14)
    _circle(draw, c, 19, PIVOT)
    _circle(draw, c, 8, WHITE)
    _circle(draw, p, 30, color, INK, 4)
    _circle(draw, p, 8, WHITE)


@dataclass(frozen=True)
class _Body:
    centers: np.ndarray
    radius: float
    pusher_radius: float


class _Table:
    """Shared rigid-body transform, including all constituent contact disks."""

    def __init__(self, body, goal, states, gate=None):
        self.body = body
        self.goal = goal
        # Fit the whole footprint at every orientation, not only the body COM.
        poses = np.vstack((states[..., 2:5].reshape(-1, 3), goal))
        obj = np.vstack([self._world(p) for p in poses])
        puck = states[..., :2].reshape(-1, 2)
        lo = np.minimum(obj.min(0) - body.radius, puck.min(0) - body.pusher_radius)
        hi = np.maximum(obj.max(0) + body.radius, puck.max(0) + body.pusher_radius)
        if gate is not None:
            lo = np.minimum(lo, [gate["left"], gate["bottom"] - 0.045])
            hi = np.maximum(hi, [gate["right"], gate["top"] + 0.045])
        self.center = (lo + hi) / 2
        self.scale = (SIZE - 70) / np.max(hi - lo)
        self.xy_scale = [self.scale, -self.scale]
        self.height = 2 * max(150, round((hi[1] - lo[1]) * self.scale / 2) + 35)
        self.walls = []
        if gate is not None:
            left, top = self.project([gate["left"], gate["top"]])
            right, bottom = self.project([gate["right"], gate["bottom"]])
            self.walls = [(left, 0, right, top), (left, bottom, right, self.height)]

    def project(self, xy):
        return [SIZE / 2, self.height / 2] + (xy - self.center) * self.xy_scale

    def _world(self, pose):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        return self.body.centers @ [[c, s], [-s, c]] + pose[:2]

    def solid(self, draw, pose, fill, outline):
        points = self.project(self._world(pose))
        r = self.body.radius * self.scale
        # A 4 px exterior outline can hide the entire passage clearance.
        edge, interior = (r, max(0, r - 3)) if self.walls else (r + 4, r)
        for p in points:
            _circle(draw, p, edge, outline)
        for p in points:
            _circle(draw, p, interior, fill)

    def paint(self, image, draw, trail, ref, color):
        for wall in self.walls:
            draw.rectangle(wall, fill="#ffd7ad", outline=ORANGE, width=2)
        self.solid(draw, self.goal, "#dcf4e9", TARGET)
        state = trail[-1]
        r = self.body.pusher_radius * self.scale
        _trail(draw, self.project(trail[:, 2:4]), color)
        _trail(draw, self.project(trail[:, :2]), PUSHER)
        self.solid(draw, state[2:5], _faded(color, 0.85), color)
        _circle(draw, self.project(state[2:4]), 6, WHITE)
        p = self.project(state[:2])
        _circle(draw, p, r, PUSHER, WHITE, 3)
        _circle(draw, p, r * 0.30, WHITE)
        if ref is not None:
            # Remove the internal arcs of the overlapping disk union. A ghost
            # outline stays visible even when the forecast overlaps its target.
            mask = Image.new("1", image.size)
            contours = ImageDraw.Draw(mask)
            points = self.project(self._world(ref[2:5]))
            offset = 0 if self.walls else 5
            radius = self.body.radius * self.scale
            for q in points:
                _dashed_ring(contours, q, radius + offset, 1)
            for q in points:
                _circle(contours, q, max(0, radius - 5) if self.walls else radius, 0)
            _dashed_ring(contours, self.project(ref[:2]), r + offset, 1)
            image.paste(REFERENCE, (0, 0, *image.size), mask)


def _error(task, predicted, actual):
    d = predicted - actual
    angle = d[0 if task == "pendulum" else 4]
    deg = abs(np.degrees(np.arctan2(np.sin(angle), np.cos(angle))))
    if task == "pendulum":
        return f"Δθ  {deg:.1f}°      Δω  {abs(d[1]):.2f} rad/s"
    return f"ΔT  {1000 * np.linalg.norm(d[2:4]):.1f} mm      Δθ  {deg:.1f}°"


@dataclass
class _Clip:
    task: str
    labels: tuple[str, ...]
    states: np.ndarray  # tracks, frames, physical state
    dt: float
    goal: np.ndarray
    comparison: tuple
    body: _Body | None
    phases: tuple[str, ...] = ()
    gate: dict | None = None

    def check(self):
        dim = {"pendulum": 2, "pushing": 8}.get(self.task)
        if dim is None:
            raise ValueError(f"Unknown playback task {self.task!r}")
        if (
            self.states.ndim != 3
            or self.states.shape[0] != len(self.labels)
            or self.states.shape[1] < 2
            or self.states.shape[2] != dim
            or not np.isfinite(self.states).all()
        ):
            raise ValueError("Expected finite synchronized tracks with at least two samples")
        if (
            not self.labels
            or len(set(self.labels)) != len(self.labels)
            or not all(isinstance(s, str) and s.strip() for s in self.labels)
        ):
            raise ValueError("Supply unique, nonempty track names")
        if self.comparison and (
            len(self.comparison) != 2
            or len(set(self.comparison)) != 2
            or not set(self.comparison).issubset(self.labels)
        ):
            raise ValueError("comparison must identify two distinct tracks, prediction then truth")
        if not (np.isfinite(self.dt) and self.dt > 0):
            raise ValueError("dt must be finite and positive")
        if self.phases and (
            len(self.phases) != self.states.shape[1]
            or not all(isinstance(s, str) and s.strip() for s in self.phases)
        ):
            raise ValueError("Expected one phase label per recorded state")
        if self.task == "pushing":
            b = self.body
            if (
                self.goal.shape != (3,)
                or not np.isfinite(self.goal).all()
                or b is None
                or b.centers.ndim != 2
                or b.centers.shape[1] != 2
                or not len(b.centers)
                or not np.isfinite(b.centers).all()
                or not (0 < b.radius < np.inf and 0 < b.pusher_radius < np.inf)
            ):
                raise ValueError("Expected finite planar goal and body geometry")
            if self.gate is not None:
                g = self.gate
                if (
                    not np.isfinite([g["left"], g["right"], g["bottom"], g["top"]]).all()
                    or g["left"] >= g["right"]
                    or g["bottom"] >= g["top"]
                ):
                    raise ValueError("Expected ordered finite passage coordinates")
        elif self.goal.size or self.body is not None or self.gate is not None:
            raise ValueError("The pendulum target is fixed at upright")

    def archive(self, path):
        data = {
            "task": self.task,
            "labels": self.labels,
            "states": self.states,
            "dt": self.dt,
            "goal": self.goal,
            "comparison": np.asarray(self.comparison, dtype=str),
            "phases": np.asarray(self.phases, dtype=str),
        }
        if self.body is not None:
            data.update(vars(self.body))
        if self.gate is not None:
            data["gate"] = json.dumps(self.gate, allow_nan=False)
        with atomic(path) as tmp:
            np.savez_compressed(tmp, **data)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            task = str(data["task"])
            body = None
            if task == "pushing":
                body = _Body(data["centers"], float(data["radius"]), float(data["pusher_radius"]))
            clip = cls(
                task,
                tuple(data["labels"].tolist()),
                data["states"],
                float(data["dt"]),
                data["goal"],
                tuple(data["comparison"].tolist()),
                body,
                tuple(data["phases"].tolist()) if "phases" in data else (),
                json.loads(str(data["gate"])) if "gate" in data else None,
            )
        clip.check()
        return clip


def _times(n, dt):
    """Use only recorded frames. Stretch short windows and hold both endpoints."""
    ticks = np.unique(np.linspace(0, n, min(n + 1, 200)).round().astype(int))
    # GIFs use hundredths of seconds. Round cumulative times to avoid drift.
    total = max(2400, dt * n * 1000, n * 20)
    times = np.rint(ticks * total / (n * 10)).astype(int) * 10
    duration = [*np.diff(times).tolist(), 800]
    duration[0] += 300
    return ticks, duration


class _Frames:
    def __init__(self, clip):
        self.clip = clip
        self.n = clip.states.shape[1] - 1
        self.table = _Table(clip.body, clip.goal, clip.states, clip.gate) if clip.body else None
        self.width = len(clip.labels) * SIZE
        self.scene_height = self.table.height if self.table else SIZE
        self.height = HEADER + self.scene_height + FOOTER
        self.base = Image.new("RGB", (self.width, self.height), WHITE)
        draw = ImageDraw.Draw(self.base)
        self.colors = []
        self.refs = []
        prediction = clip.comparison[0] if clip.comparison else None
        baseline = next(i for i, label in enumerate(clip.labels) if label != prediction)
        for i, label in enumerate(clip.labels):
            center = SIZE * i + SIZE // 2
            color = BLUE if not i else ACCENTS[(i - 1) % len(ACCENTS)]
            ref = baseline if i != baseline else None
            if label == prediction:
                ref = clip.labels.index(clip.comparison[1])
                color = ORANGE
            elif i == baseline and len(clip.labels) > 1:
                color = REFERENCE
            self.refs.append(ref)
            self.colors.append(color)
            if i:
                draw.line((i * SIZE, 18, i * SIZE, HEADER + self.scene_height - 16), GHOST, 3)
            _text(draw, (center, 36), label, SIZE - 36, 40, color, bold=True)
            if ref is not None:
                _dashes(draw, (center - 146, 84), (center - 78, 84))
                _text(draw, (center - 62, 84), clip.labels[ref], 304, 31, REFERENCE, anchor="lm")
            else:
                _circle(draw, (center - 71, 84), 12, "#dcf4e9", TARGET, 4)
                _text(draw, (center - 46, 84), "Goal", 184, 31, TARGET, anchor="lm")

    def __call__(self, step):
        clip = self.clip
        frame = self.base.copy()
        for i, (color, ref) in enumerate(zip(self.colors, self.refs, strict=True)):
            tile = Image.new("RGB", (SIZE - 6, self.scene_height), WHITE)
            draw = ImageDraw.Draw(tile)
            ghost = None if ref is None else clip.states[ref, step]
            start = max(0, step - max(4, round(0.35 / clip.dt)))
            trail = clip.states[i, start : step + 1]
            if self.table:
                self.table.paint(tile, draw, trail, ghost, color)
            else:
                _pendulum(draw, trail, ghost, color)
            frame.paste(tile, (SIZE * i + 2, HEADER))

        draw = ImageDraw.Draw(frame)
        y = HEADER + self.scene_height
        draw.line((26, y, self.width - 26, y), GHOST, 5)
        draw.line((26, y, 26 + step / self.n * (self.width - 52), y), BLUE, 6)
        clock = f"Step {step} / {self.n}     {step * clip.dt:.2f} s"
        if clip.phases:
            clock += f"     ·     {clip.phases[step]}"
        clock_width = (self.width - 60) * (0.46 if clip.comparison else 1)
        _text(draw, (30, y + 44), clock, clock_width, 32, anchor="lm")
        if clip.comparison:
            p, a = (clip.labels.index(k) for k in clip.comparison)
            error = _error(clip.task, clip.states[p, step], clip.states[a, step])
            _text(
                draw,
                (self.width - 30, y + 44),
                f"Prediction error     {error}",
                self.width - 100 - clock_width,
                32,
                ORANGE,
                bold=True,
                anchor="rm",
            )
        return frame.resize((self.width // 2, self.height // 2), Image.Resampling.LANCZOS)


def _paths(stem):
    return tuple(Path(str(stem) + suffix) for suffix in (".gif", ".png", ".npz"))


def _write(clip, stem):
    gif, png, _ = _paths(stem)
    view = _Frames(clip)
    ticks, duration = _times(view.n, clip.dt)
    picks = np.unique([0, view.n // 2, view.n])
    sheet = Image.new("RGB", (view.width // 2, len(picks) * view.height // 2), WHITE)
    for i, t in enumerate(picks):
        sheet.paste(view(t), (0, i * view.height // 2))
    with atomic(png) as path:
        sheet.save(path)
    # One palette avoids flickering edges and keeps the file small. Retain
    # palette indices in memory instead of hundreds of full RGB rasters.
    palette = sheet.quantize(colors=256)
    frames = [view(t).quantize(palette=palette, dither=Image.Dither.NONE) for t in ticks]
    with atomic(gif) as path:
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=duration,
            optimize=False,
            disposal=1,
        )
    return gif, png


def render(task, stem, tracks, *, goal=None, dt=None, comparison=None, phases=(), gate=None):
    """Write .npz, .gif and .png siblings. Return the two viewable paths.

    Pass an ordered mapping of panel names to aligned (time, state) arrays,
    beginning with the reference. The optional pair names the prediction and
    its same-command ground truth. Only that pair gets a numeric comparison.
    For passage trials, supply the scoring gate to overlay both forbidden walls.
    """
    if not tracks:
        raise ValueError("No motion tracks supplied")
    body = None
    if task == "pushing":
        from .pushing import CENTERS, PUSHER_RADIUS, RADIUS

        body = _Body(CENTERS, RADIUS, PUSHER_RADIUS)
    if dt is None:
        dt = 0.05 if task == "pushing" else 0.02
    clip = _Clip(
        task,
        tuple(tracks),
        np.stack(list(tracks.values())).astype(np.float64),
        float(dt),
        np.asarray([] if goal is None else goal, dtype=np.float64),
        () if comparison is None else tuple(comparison),
        body,
        tuple(phases),
        gate,
    )
    clip.check()
    clip.archive(_paths(stem)[2])
    return _write(clip, stem)


def main():
    parser = argparse.ArgumentParser(description="Rebuild motion GIF and PNG from saved states")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("archive", type=Path, nargs="?", help="Motion .npz archive")
    group.add_argument(
        "--gallery", type=Path, help="Collect motion clips recursively under this directory"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Fresh output stem, or .html path with --gallery"
    )
    args = parser.parse_args()
    if args.gallery is not None:
        from .gallery import build

        print(build(args.gallery, args.out))
        return
    if any(path.exists() for path in _paths(args.out)[:2]):
        parser.error("Choose a fresh output stem")
    for path in _write(_Clip.load(args.archive), args.out):
        print(path)


if __name__ == "__main__":
    main()
