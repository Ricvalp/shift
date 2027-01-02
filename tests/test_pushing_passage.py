"""Invented geometric shapes, mock transitions and archive checks. No simulator or renderer."""

import numpy as np
import pytest

from rechunk.recovery import pushing_passage as passage
from rechunk.recovery.playback import _Body, _Clip, _Table

GATE = dict(left=0.1, right=0.12, bottom=-0.3, top=0.3, margin_m=0.004)


@pytest.mark.parametrize(
    "start,end,expected",
    [
        ((-1, 2), (2, 2), 0),  # traverses both side faces
        ((-1, 2), (3, 0), 0),  # diagonal transit
        ((0.5, 0), (0.5, 2), 0),  # terminates inside
        ((0, 1), (0, 1), 0),  # stationary at corner
        ((-1, 1), (0, 0), np.sqrt(0.5)),  # interior projection of left corner
        ((1, 0), (2, 1), np.sqrt(0.5)),  # interior projection of right corner
        ((-2, 0.75), (3, 0.75), 0.25),  # parallel to face
        ((0.5, -1), (0.5, 0.9), 0.1),
        ((-0.25, 2), (-0.25, 2), 0.25),
        ((2, 0), (2, 0), np.sqrt(2.0)),
    ],
)
def test_distance_to_semi_infinite_wall(start, end, expected):
    for a, b in ((start, end), (end, start)):
        values = np.asarray([*a, *b], dtype=float)
        assert passage._distance(*values, 0, 1, 1) == pytest.approx(expected)


def test_rotating_disk_sweeps_into_wall_despite_clear_chord(monkeypatch):
    # A single unit arm rotating past vertical. The endpoints have y=cos(.1)
    # but the centre touches y=1 halfway. The tool is far from the slab.
    monkeypatch.setattr(passage.p, "CENTERS", np.array([[1.0, 0.0]]))
    monkeypatch.setattr(passage, "_LEVERS", np.array([1.0, 0.0]))
    monkeypatch.setattr(passage, "_RADII", np.array([0.01, 0.01]))
    states = np.zeros((1, 2, 8))
    states[0, :, 0] = -2
    states[0, :, 4] = np.pi / 2 + np.array([-0.1, 0.1])
    top = 1.009
    assert np.cos(0.1) + 0.01 < top
    gap = passage._gap(passage._sweep(states), -0.05, 0.05, top, 1)
    assert -0.00101 < gap.item() <= -0.001


def test_empty_prefix_measures_both_tool_and_body():
    starts = np.zeros((3, 1, 8))
    starts[1, 0, :2] = [0.11, 0.3]  # tool hits upper wall
    starts[2, 0, 2:4] = [0.11, -0.3]  # T hits lower wall
    result = passage.score(starts, np.empty((3, 0, 2)), GATE)
    assert np.isfinite(result["clearance_m"]).all()
    np.testing.assert_array_equal(result["collision"], [False, True, True])
    assert not result["crossed"].any()


def test_batched_score_includes_substeps_and_checks_replay(monkeypatch):
    def artificial_step(x, u, jac, *, trace):
        # The tool detours into the upper wall, then comes back. The
        # object advances along +x. Control frames alone miss the violation.
        end = x.copy()
        end[:, 2] += 0.08
        middle = x.copy()
        middle[:, 0] = 0.11
        middle[:, 1] = 2 * u[:, 1]
        trace.extend([middle, end])
        return end, None

    monkeypatch.setattr(passage.p, "_step", artificial_step)
    monkeypatch.setattr(passage, "_BLOCK", 3)
    x = np.zeros((2, 2, 3, 8))
    x[..., 2] = [0, 0.08, 0.16]
    x[1, ..., 2] += 0.14  # already beyond the slab
    u = np.zeros((2, 2, 2, 2))
    u[0, 1, 0, 1] = 0.15
    u[1, 0, 1, 1] = -0.15
    result = passage.score(x, u, GATE)
    np.testing.assert_array_equal(result["collision"], [[False, True], [True, False]])
    np.testing.assert_array_equal(result["crossed"], [[True, True], [False, False]])
    assert result["clearance_m"].shape == (2, 2)
    assert passage.score(x[0, 1], u[0, 1], GATE)["collision"]
    x[0, 0, 2, 2] += 0.01
    with pytest.raises(ValueError, match="exact substeps"):
        passage.score(x, u, GATE)


@pytest.mark.parametrize("gate", [None, GATE])
def test_archive_and_camera_preserve_gate_geometry(tmp_path, gate):
    clip = _Clip(
        task="pushing",
        labels=("Example",),
        states=np.zeros((1, 2, 8)),
        dt=0.05,
        goal=np.zeros(3),
        comparison=(),
        body=_Body(np.zeros((1, 2)), 0.02, 0.01),
        gate=gate,
    )
    path = tmp_path / "example.npz"
    clip.archive(path)
    restored = _Clip.load(path)
    assert restored.gate == gate
    view = _Table(restored.body, restored.goal, restored.states, restored.gate)
    if gate is None:
        assert view.walls == []
    else:
        upper, lower = view.walls
        assert 0 == upper[1] < upper[3] < lower[1] < lower[3] == view.height
        np.testing.assert_allclose(upper[2:], view.project([gate["right"], gate["top"]]))
        np.testing.assert_allclose(lower[:2], view.project([gate["left"], gate["bottom"]]))
