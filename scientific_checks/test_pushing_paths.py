"""User-run nominal motion checks for the exact pushing tasks."""

import json

import numpy as np
import pytest

from rechunk.recovery import pushing as p
from rechunk.recovery import pushing_paths as paths


@pytest.mark.parametrize("name", paths.NAMES)
def test_nominal_path(name):
    cfg = paths.settings(name)
    train, phases = cfg["train_times"], cfg["phases"]
    assert len(set(train)) == len(train) == 6
    assert set(phases) == {"approach", "contact", "rotation"}
    starts = [*train, *phases.values()]
    assert len(set(starts)) == len(starts)
    assert min(starts) >= 0 and max(starts) + 4 + 32 <= cfg["steps"]
    demo = paths.data(name)
    audit = paths.audit(name, demo)
    json.dumps(audit, allow_nan=False)
    assert set(demo) == {"x", "u", "goal"}
    assert demo["x"].shape == (1, cfg["steps"] + 1, 8)
    assert demo["u"].shape == (1, cfg["steps"], 2)
    x, u = demo["x"][0], demo["u"][0]
    np.testing.assert_allclose(x[1:, :2] - x[:-1, :2], p.DT * u, atol=1e-14)
    assert np.max(np.abs(u)) <= p.ACTION_LIMIT
    assert not p.success(x[0], demo["goal"])
    assert p.success(x[-5:], demo["goal"]).all()
    assert not p.contact(x[phases["approach"] : phases["approach"] + 5]).any()
    assert p.contact(x[phases["contact"] : phases["contact"] + 5]).any()
    assert p.contact(x[phases["rotation"] + 4])
    assert abs(x[phases["rotation"] + 4, 7]) > 0.1


def test_passage_keeps_original_dynamics_and_motion():
    original = paths.data("original")
    passage = paths.data("passage")
    for k in original:
        np.testing.assert_array_equal(original[k], passage[k])
    x0, u = p._reference()
    np.testing.assert_array_equal(original["x"][0, 0], x0)
    np.testing.assert_array_equal(original["u"][0], u)
    np.testing.assert_array_equal(original["goal"], p.GOAL)
    assert paths.settings("original") == paths.settings("passage")


def test_t_moves_in_both_lobes():
    demo = paths.data("s-curve")
    audit = paths.audit("s-curve", demo)
    i, j = audit["lobe_frames"]
    com = demo["x"][0, :, 2:4]
    chord = com[-1] - com[0]
    offsets = com[[i, j]] - com[0]
    distance = (chord[0] * offsets[:, 1] - chord[1] * offsets[:, 0]) / np.linalg.norm(chord)
    assert distance.min() < -0.02 and distance.max() > 0.02
    assert np.prod(audit["signed_turns_rad"]) < 0
    with pytest.raises(ValueError, match="both sides"):
        paths._s_curve(np.linspace([0, 0], [1, 0], 24))


def test_crossbar_release_then_stem():
    demo = paths.data("switch")
    audit = paths.audit("switch", demo)
    a, b = audit["last_bar_frame"], audit["first_stem_frame"]
    x = demo["x"][0]
    assert a + 6 < b
    # Transform tool centres to the T frame to check the disk identities.
    for index, stem in [(a, False), (b, True)]:
        tool = x[index, :2] - x[index, 2:4]
        c, s = np.cos(x[index, 4]), np.sin(x[index, 4])
        body = np.array([[c, s], [-s, c]]) @ tool
        touched = p.CENTERS[np.linalg.norm(p.CENTERS - body, axis=1) < p.PUSHER_RADIUS + p.RADIUS]
        assert len(touched) and np.all((touched[:, 1] < 0.01) == stem)
    assert np.min(p.penetration(x[a:b])) <= -0.01
    with pytest.raises(ValueError, match="separation"):
        paths._switch(x[np.r_[0 : a + 1, b : len(x)]])


def test_two_rotations_with_a_pause():
    demo = paths.data("double-rotation")
    audit = paths.audit("double-rotation", demo)
    a, b = audit["pause_frames"]
    x = demo["x"][0]
    assert abs(x[a, 4] - x[0, 4]) >= 0.5
    assert abs(x[-1, 4] - x[b, 4]) >= 0.5
    assert np.ptp(x[a : b + 1, 4]) < 0.01
    assert not np.any(p.contact(x[a : b + 1]))
    x[b:, 4] = x[b, 4]
    with pytest.raises(ValueError, match="Each rotation"):
        paths._double_rotation(x)


def test_audit_rejects_modified_goals_and_corrupt_replay():
    demo = paths.data("original")
    with pytest.raises(ValueError, match="fixed task"):
        paths.audit("original", dict(demo, goal=demo["x"][0, -1, 2:5]))
    demo["x"][0, 20, 2] += 1e-5
    with pytest.raises(ValueError, match="inconsistent dynamics"):
        paths.audit("original", demo)
