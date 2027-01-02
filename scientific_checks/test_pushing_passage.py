"""Operator-run integration checks of the passage and exact physical dynamics."""

import json

import numpy as np
import pytest

from rechunk.recovery import pushing as p
from rechunk.recovery import pushing_passage as passage


@pytest.fixture(scope="module")
def expert():
    initial, u = p._reference()
    x = np.empty((len(u) + 1, 8))
    x[0] = initial
    for i, command in enumerate(u):
        x[i + 1] = p.exact_step(x[i], command)
    gate = json.loads(json.dumps(passage.design(x, u), allow_nan=False))
    return x, u, gate


def test_expert_gate_and_prefix_consistency(expert):
    x, u, gate = expert
    result = passage.score(x, u, gate)
    assert result["crossed"] and not result["collision"] and p.success(x[-1], p.GOAL)
    assert result["clearance_m"] >= gate["margin_m"]
    assert result["clearance_m"] == pytest.approx(0.004, abs=1e-10)
    for i in [0, len(u) // 2, len(u)]:
        before = passage.score(x[: i + 1], u[:i], gate)
        after = passage.score(x[i:], u[i:], gate)
        assert min(before["clearance_m"], after["clearance_m"]) == pytest.approx(
            result["clearance_m"], abs=1e-12
        )
    for direction in [-1, 1]:
        # A global translation changes neither controls nor relative
        # physical dynamics. It must violate the corresponding wall.
        shifted = x.copy()
        shifted[:, [1, 3]] += 0.06 * direction
        replay = passage.score(shifted, u, gate)
        assert replay["crossed"] and replay["collision"]
        with pytest.raises(ValueError, match="original"):
            passage.design(shifted, u)


def test_clearance_bounds_against_independently_sampled_poses(expert):
    x, u, gate = expert
    frames = [x[:-1]]
    actual, _ = p._step(x[:-1], u, False, trace=frames)
    np.testing.assert_allclose(actual, x[1:], rtol=0, atol=1e-12)
    assert len(frames) == p.SUBSTEPS + 1
    states = np.stack(frames, axis=1)
    sweep = passage._sweep(states)

    # Independently rotate each centre as a complex number, then measure
    # the distance from each point to its closest point in the wall.
    f = np.linspace(0, 1, 129)[None, None, :, None]
    z = states[:, :-1, None, :] * (1 - f) + states[:, 1:, None, :] * f
    offsets = p.CENTERS[:, 0] + 1j * p.CENTERS[:, 1]
    com = z[..., 2] + 1j * z[..., 3]
    disks = com[..., None] + offsets * np.exp(1j * z[..., 4, None])
    tool = z[..., 0] + 1j * z[..., 1]
    points = np.concatenate((disks, tool[..., None]), axis=-1)
    radii = np.r_[np.full(len(offsets), p.RADIUS), p.PUSHER_RADIUS]
    wall_x = np.clip(points.real, gate["left"], gate["right"])
    for sign, height in ((1, gate["top"]), (-1, -gate["bottom"])):
        wall_y = np.maximum(height, sign * points.imag)
        sampled = np.hypot(wall_x - points.real, wall_y - sign * points.imag) - radii
        bound = passage._gap(sweep, gate["left"], gate["right"], height, sign)
        assert np.all(bound <= sampled.min(axis=(1, 2, 3)) + 1e-14)
        assert bound.min() == pytest.approx(gate["margin_m"], abs=1e-10)
        assert sampled.min() - bound.min() < 3e-6
