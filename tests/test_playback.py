"""Rendering from invented poses only. No learned models or simulator calls."""

import numpy as np
import pytest
from PIL import Image

from rechunk.recovery.gallery import build
from rechunk.recovery.maps import _grid
from rechunk.recovery.playback import (
    _Clip,
    _error,
    _Frames,
    _Table,
    _times,
    _write,
    recovery_map,
    render,
)


def test_pendulum_clock_comparison_and_safe_gallery(tmp_path):
    p = tmp_path / "motion" / "expert.1"
    predicted = np.array([[0, 0], [1, 1], [2 * np.pi - 0.1, -2.0]])
    actual = np.zeros_like(predicted)
    tag = "</script> & ."
    tracks = {"Predicted": predicted, tag: actual}
    gif, png = render("pendulum", p, tracks, comparison=("Predicted", tag))
    with Image.open(gif) as animation, Image.open(png) as still:
        assert animation.n_frames == 3
        assert still.height == 3 * animation.height
        assert still.width == animation.width
        assert animation.info["duration"] >= 300
        animation.seek(2)
        assert animation.info["duration"] >= 800
    # Distinct tracks must stay aligned, even if the prediction is listed first.
    clip = _Clip.load(p.parent / "expert.1.npz")
    assert _Frames(clip).refs == [1, None]
    assert _error("pendulum", predicted[-1], actual[-1]) == "Δθ  5.7°      Δω  2.00 rad/s"
    replay = _write(clip, tmp_path / "still")
    assert replay[0].read_bytes() == gif.read_bytes()
    assert replay[1].read_bytes() == png.read_bytes()
    out = build(tmp_path, tmp_path / "view" / "index.html")
    html = out.read_text()
    assert tag not in html and r"\u003c/script> & ." in html
    assert "../motion/expert.1.gif" in html
    with pytest.raises(ValueError, match="fresh"):
        build(tmp_path, out)


def test_pushing_projection_and_units(tmp_path):
    x = np.zeros((2, 8))
    x[:, 0] = -0.12
    x[1, 2:5] = [0.003, 0.004, np.pi / 2]
    p = tmp_path / "motion" / "push"
    render("pushing", p, {"T": x}, goal=[0.1, 0.2, 0])
    c = _Clip.load(p.with_suffix(".npz"))
    view = _Table(c.body, c.goal, c.states)
    # Positive quarter-turn takes +x to +y (screen up).
    rot = view._world(x[-1, 2:5]) - x[-1, 2:4]
    np.testing.assert_allclose(rot, c.body.centers[:, ::-1] * [-1, 1], atol=1e-14)
    u, v = view.project([[0, 0], [0.1, 0.1]])
    np.testing.assert_allclose(v - u, [0.1 * view.scale, -0.1 * view.scale])
    assert _error("pushing", x[1], x[0]) == "ΔT  5.0 mm      Δθ  90.0°"
    assert c.dt == 0.05
    assert c.comparison == ()


def test_malformed_tracks_do_not_write(tmp_path):
    x = np.zeros((3, 2))
    for tracks in ({"Expert": x, "Test": x[:-1]}, {"Expert": x + np.nan}, {"Test": x[:1]}):
        with pytest.raises(ValueError):
            render("pendulum", tmp_path / "out", tracks)
    with pytest.raises(ValueError, match="distinct"):
        render("pendulum", tmp_path / "out", {"Actual": x}, comparison=("Actual", "Forecast"))
    with pytest.raises(ValueError, match="geometry"):
        render("pushing", tmp_path / "out", {"Rollout": np.zeros((2, 8))})
    assert not list(tmp_path.iterdir())


def test_long_movie_decimation_preserves_ends_and_clock():
    ticks, duration = _times(500, 0.02)
    assert ticks[0] == 0 and ticks[-1] == 500
    assert np.all(np.diff(ticks) > 0)
    assert sum(duration) == 10000 + 300 + 800


def test_recovery_grid_counting_and_missing_cells(tmp_path):
    def row(x, y, ok):
        return {"policy": "Base", "phase": "contact", "dx": x, "dy": y, "success": ok}

    rows = [row(-0.2, 0.2, False), row(-0.2, 0.2, True), row(0, 0, False)]
    _, _, xs, ys, values, counts = _grid(rows)
    assert list(xs) == [-0.2, 0]
    assert list(ys) == [0, 0.2]
    assert values[0, 0, 1, 0] == 0.5 and counts[0, 0, 1, 0] == 2
    assert values[0, 0, 0, 1] == 0 and np.isnan(values[0, 0, 1, 1])
    png, pdf = recovery_map(tmp_path / "grid", rows)
    assert png.read_bytes().startswith(b"\x89PNG")
    assert pdf.read_bytes().startswith(b"%PDF-")
    with pytest.raises(ValueError):
        _grid([row(0, 0, np.nan)])
