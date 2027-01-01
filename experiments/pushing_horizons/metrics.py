"""Time-aligned trial scores and paired contrasts for the 1B replanning study."""

import numpy as np

from rechunk.recovery import pushing

_EVENTS = ("success", "final_success")
_ERRORS = ("state_error", "position_error_m", "rotation_error_rad")
# first_success uses -1 for no hit. It is a trial record, never a mean or delta.
METRICS = (*_EVENTS, "min_goal_error", *(f"{k}_{s}" for k in _ERRORS for s in (4, 8, "mean")))


def _real(a):
    a = np.asarray(a)
    if a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite real-valued observations")
    return a.astype(np.float64, copy=False)


def score(states, reference, goal) -> dict[str, np.ndarray]:
    """Score one group against the expert suffix starting at its handoff time.

    Frame 0 is the reached state. Goal attainment includes this frame as in the
    original evaluation. Tracking means cover frames 1 through T so each command
    contributes once regardless of how often the policy replans.
    """
    from rechunk.recovery.transport import dynamics

    x, ref, target = map(_real, (states, reference, goal))
    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] < 9 or x.shape[2] != 8:
        raise ValueError("Expected a nonempty batch of 8D trajectories with at least 8 actions")
    if ref.shape != x.shape[1:] or target.shape != (3,):
        raise ValueError("Expected one time-aligned expert suffix and one 3D goal pose")

    with np.errstate(over="raise", invalid="raise"):
        miss = pushing.goal_error(x, target)
        hit = miss <= 1.0
        success = hit.any(axis=1)
        result = {
            "success": success,
            "final_success": hit[:, -1],
            "min_goal_error": miss.min(axis=1),
            "first_success": np.where(success, hit.argmax(axis=1), -1),
        }
        # Use the same angle branch and per-component scales as the teacher audit.
        residual = dynamics(pushing).residual(x, ref)
        errors = (
            np.linalg.norm(residual, axis=-1),
            np.linalg.norm(x[..., 2:4] - ref[:, 2:4], axis=-1),
            np.abs(residual[..., pushing.ANGLE]) * pushing.STATE_SCALE[pushing.ANGLE],
        )
        for name, error in zip(_ERRORS, errors, strict=True):
            result[f"{name}_4"] = error[:, 4]
            result[f"{name}_8"] = error[:, 8]
            result[f"{name}_mean"] = error[:, 1:].mean(axis=1)
    return result


def paired(left, right) -> dict[str, float | int]:
    """Mean left minus right over pre-aligned trials. Lower errors favor the left."""
    result = {}
    n = None
    for field in METRICS:
        a, b = _real(left[field]), _real(right[field])
        if n is None:
            n = a.size
        if n == 0 or a.shape != (n,) or b.shape != (n,):
            raise ValueError(f"Unpaired observations for {field}")
        if field in _EVENTS:
            if not (np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
                raise ValueError(f"Expected binary observations for {field}")
            result[f"wins_{field}"] = int(np.count_nonzero(a > b))
            result[f"losses_{field}"] = int(np.count_nonzero(a < b))
        with np.errstate(over="raise", invalid="raise"):
            result[f"delta_{field}"] = float(np.mean(a - b))
    return result
