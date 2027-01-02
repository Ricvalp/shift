"""One deterministic demonstration per exact-dynamics pushing task.

All schedules, goals and sampling times are fixed. The new motions were
designed in the nominal plant before running a teacher or student. Goals
are the nominal final poses rounded to centimetres and hundredths of a
radian, stored explicitly to expose any change in the underlying dynamics.
"""

import numpy as np

from . import pushing as p

NAMES = ("original", "s-curve", "switch", "double-rotation", "passage")


def settings(name):
    """Return control count and prefix start times without rolling out the plant."""
    if name in ("original", "passage"):
        steps, train, phases = p.STEPS, [4, 12, 17, 26, 34, 41], (6, 15, 33)
    elif name == "s-curve":
        steps, train, phases = 144, [4, 14, 30, 51, 70, 94], (6, 16, 62)
    elif name == "switch":
        steps, train, phases = 144, [4, 12, 20, 69, 80, 96], (6, 15, 82)
    elif name == "double-rotation":
        steps, train, phases = 144, [4, 12, 27, 69, 80, 96], (6, 15, 82)
    else:
        raise ValueError(f"Unknown pushing task {name!r}")
    return {
        "steps": steps,
        "train_times": train,
        "phases": dict(zip(("approach", "contact", "rotation"), phases, strict=True)),
    }


def _steer(steps):
    """Slide the tool along the broad face to alternate the moment arm."""
    # Control index and world-frame velocities in m/s.
    knots = [
        (0, 0.07, 0),
        (7, 0.15, 0),
        (17, 0.15, 0),
        (20, 0.15, -0.15),
        (27, 0.18, -0.12),
        (29, 0.18, -0.10),
        (32, 0.085, 0.19),
        (44, 0.135, 0.16),
        (51, 0.17, 0.13),
        (56, 0.15, -0.03),
        (64, 0.16, -0.02),
        (70, 0.09, -0.16),
        (75, 0.12, -0.12),
        (82, 0.11, -0.17),
        (93, 0.16, -0.12),
        (104, 0.18, -0.09),
        (107, 0.17, -0.02),
        (111, 0.11, 0.13),
        (116, 0.12, 0.03),
        (121, 0, 0),
        (127, -0.09, -0.04),
        (133, 0, 0),
    ]
    t, vx, vy = np.array(knots).T
    return np.column_stack([np.interp(np.arange(steps), t, v) for v in (vx, vy)])


def _two_strokes(original, steps, brake, transit, push):
    """Stop the original stroke early, withdraw and reapproach in free space."""
    u = np.zeros((steps, 2))
    u[:brake] = original[:brake]
    u[brake : brake + 5] = np.linspace(original[brake], [0, 0], 5)
    start = brake + 21
    u[brake + 5 : start, 0] = np.interp(np.arange(16), [0, 4, 11, 15], [0, -0.18, -0.18, 0])
    weights = np.interp(np.arange(start, 78), [start, start + 4, 73, 77], [0.2, 1, 1, 0.2])
    u[start:78] = weights[:, None] * transit
    stroke = np.interp(np.arange(78, steps), [78, 82, 106, 112, 118, 124], [0.4, 1, 1, 0, -0.6, 0])
    u[78:] = stroke[:, None] * push
    return u


def _reference(name):
    steps = settings(name)["steps"]
    if name == "s-curve":
        x0 = np.array([-0.23, 0, 0, 0, np.pi / 2, 0, 0, 0])
        return x0, _steer(steps), np.array([0.56, 0.01, 2.82])
    x0, u = p._reference()
    if name == "switch":
        # Approach the stem tip after releasing the left crossbar disk.
        u = _two_strokes(u, steps, 24, [0.042, -0.058], [0.158, -0.064])
        return x0, u, np.array([0.12, -0.01, 0.65])
    if name == "double-rotation":
        # Return to the left crossbar after the first clockwise rotation.
        u = _two_strokes(u, steps, 36, [0.050, 0.137], [0.132, -0.107])
        return x0, u, np.array([0.24, -0.07, -1.27])
    return x0, u, p.GOAL.copy()


def data(name):
    """Integrate one nominal trajectory using only the applied controls."""
    x0, u, goal = _reference(name)
    x = np.empty((len(u) + 1, 8))
    x[0] = x0
    for t, velocity in enumerate(u):
        x[t + 1] = p.exact_step(x[t], velocity)
    return {"x": x[None], "u": u[None], "goal": goal}


def _s_curve(com):
    """Certify two lobes in the T's path relative to its end-to-end chord."""
    chord = com[-1] - com[0]
    length = np.linalg.norm(chord)
    if length < 0.15:
        raise ValueError("S-curve has insufficient forward progress")
    offset = com - com[0]
    lateral = offset @ np.array([-chord[1], chord[0]]) / length
    i, j = sorted((int(np.argmax(lateral)), int(np.argmin(lateral))))
    if min(lateral.max(), -lateral.min()) < 0.02:
        raise ValueError("S-curve needs two centimetres of travel on both sides of the chord")
    segments = np.diff(com[[0, i, j, -1]], axis=0)
    if np.min(segments @ chord / length) < 0.03:
        raise ValueError("S-curve lobes are not spatially separated")
    headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    turns = np.diff(headings)
    if turns.min() > -0.15 or turns.max() < 0.15:
        raise ValueError("S-curve needs two substantial turns in opposite directions")
    return {
        "lobe_frames": [i, j],
        "signed_excursions_m": lateral[[i, j]].tolist(),
        "signed_turns_rad": turns.tolist(),
    }


def _switch(x):
    """Require two distinct contact regions with a genuine disengagement."""
    depth = p.RADIUS + p.PUSHER_RADIUS - p._geometry(x)[2]
    bar = depth[:, :5].max(axis=1)
    stem = depth[:, 5:].max(axis=1)
    first = np.flatnonzero((bar > 0) & (stem <= 0))
    second = np.flatnonzero((bar <= 0) & (stem > 0))
    if len(first) < 5 or len(second) < 5 or first[-1] >= second[0]:
        raise ValueError("Expected sustained crossbar contact followed by stem contact")
    gap = -depth[first[-1] + 1 : second[0]].max(axis=1)
    if len(gap) < 6 or not np.any(np.convolve(gap >= 0.01, np.ones(6), "valid") == 6):
        raise ValueError("Switch requires at least six consecutive frames of clear separation")
    return {
        "bar_contact_frames": len(first),
        "stem_contact_frames": len(second),
        "last_bar_frame": int(first[-1]),
        "first_stem_frame": int(second[0]),
        "max_gap_m": float(gap.max()),
    }


def _double_rotation(x):
    """Measure separate strokes on the integrator's unwrapped angle."""
    a, b = 60, 66
    turns = np.diff(x[[0, a, b, -1], 4])[[0, 2]]
    pause = x[a : b + 1]
    if np.any(turns > -0.5):
        raise ValueError("Each rotation must reach half a radian clockwise")
    if np.max(np.abs(pause[:, 7])) > 0.01 or np.any(p.contact(pause)):
        raise ValueError("Expected a settled disengagement between the two rotations")
    return {
        "signed_turns_rad": turns.tolist(),
        "pause_frames": [a, b],
        "pause_max_speed_rad_s": float(np.max(np.abs(pause[:, 7]))),
    }


def _qualify(name, x, u, goal):
    if not np.isfinite(u).all() or np.max(np.abs(u)) > p.ACTION_LIMIT:
        raise ValueError(f"{name} demonstration has invalid controls")
    depth = p.penetration(x)
    if depth[0] >= 0 or depth[-1] >= 0 or not 0 < depth.max() < 0.01:
        raise ValueError(f"{name} demonstration has invalid contact geometry")
    if p.success(x[0], goal) or not p.success(x[-5:], goal).all():
        raise ValueError(f"{name} demonstration fails the fixed target test")
    if np.max(np.abs(x[-1, 5:])) > 1e-3:
        raise ValueError(f"{name} demonstration has not settled")
    metrics = {
        "task": name,
        "steps": len(u),
        "goal": goal.tolist(),
        "final_goal_error": float(p.goal_error(x[-1], goal)),
        "max_penetration_m": float(depth.max()),
        "contact_frames": int(np.count_nonzero(depth > 0)),
    }
    if name == "s-curve":
        metrics.update(_s_curve(x[:, 2:4]))
    elif name in ("switch", "double-rotation"):
        if (depth[48:78] >= 0).any() or np.count_nonzero(depth[78:] > 0) < 5:
            raise ValueError("Expected clear transit then sustained recontact")
        metrics.update(_switch(x) if name == "switch" else _double_rotation(x))
    return metrics


def audit(name, data):
    """Check independent one-step replay, the fixed goal and the motion itself."""
    x0, u, goal = _reference(name)
    x = np.asarray(data["x"])
    if (
        x.shape != (1, len(u) + 1, 8)
        or not np.isfinite(x).all()
        or not np.array_equal(data["u"], u[None])
        or not np.array_equal(data["goal"], goal)
        or not np.array_equal(x[0, 0], x0)
    ):
        raise ValueError(f"{name} demonstration does not match the fixed task")
    x = x[0]
    replay_error = float(np.max(np.abs(p.exact_step(x[:-1], u) - x[1:])))
    if replay_error > 1e-12:
        raise ValueError(f"{name} demonstration has inconsistent dynamics")
    metrics = _qualify(name, x, u, goal)
    return {**metrics, "replay_max_abs_error": replay_error}
