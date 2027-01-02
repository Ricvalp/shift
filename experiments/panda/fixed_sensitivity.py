"""Initial PATCH tangent diagnostic. No step or acceptance decision uses this output."""

import numpy as np

from rechunk.geometry.box import failure_detail
from rechunk.geometry.linear import Failure, inf
from rechunk.geometry.options import Options
from rechunk.recovery.transport import BoundedSystem

from .fixed_dynamics import ScheduledArm

# End-exclusive slices in mjx_backend.Chart. All residuals are in scaled units.
GROUPS = {
    "arm_angle": slice(0, 7),
    "finger_position": slice(7, 9),
    "cube_position": slice(9, 12),
    "cube_rotation": slice(12, 15),
    "arm_velocity": slice(15, 22),
    "finger_velocity": slice(22, 24),
    "cube_velocity": slice(24, 27),
    "cube_angular_velocity": slice(27, 30),
    "arm_target": slice(30, 37),
    "finger_target": slice(37, 38),
    "arm_warmstart": slice(38, 45),
    "finger_warmstart": slice(45, 47),
    "cube_linear_warmstart": slice(47, 50),
    "cube_angular_warmstart": slice(50, 53),
}


def diagnose(dyn, x0, expert_prefix, proposal_prefix, expert_chunk, options, *, fixed=True):
    """Measure Dv − b at s=0 with the same rollout metric and mixed term as PATCH.

    Ratios above one exceed the solver compatibility threshold. A rank rejection
    precedes the tangent solve, so those rows deliberately have no residual.
    The initial equation alone cannot diagnose failures later in continuation.
    """
    opt = Options(**options)
    p0, p1, expert = [
        np.asarray(a, dtype=float) for a in (expert_prefix, proposal_prefix, expert_chunk)
    ]
    if p0.shape != p1.shape or any(
        a.ndim != 2 or not len(a) or a.shape[1] != 8 for a in (p0, expert)
    ):
        raise ValueError("Expected paired (K,8) prefixes and a (B,8) block")
    if not all(np.all(np.abs(a) <= 1) for a in (p0, p1, expert)):
        raise ValueError("Expected finite normalized commands in [-1, 1]")
    if np.shape(x0) != (53,) or np.shape(dyn.scale) != (53,) or dyn.limit != 1.0:
        raise ValueError("Expected 53 Panda state coordinates and normalized controls")
    if fixed:
        if not np.array_equal(p0[:, 7], p1[:, 7]):
            raise ValueError("Fixed prefix must use the expert finger schedule")
        prefix_dyn = ScheduledArm(dyn, p0[:, 7])
        dyn = ScheduledArm(dyn, expert[:, 7])
        p0, p1, expert = (a[:, :7] for a in (p0, p1, expert))
    else:
        prefix_dyn = dyn
    result = dict(
        fixed=fixed,
        reason="ok",
        rank=None,
        rank_cutoff=None,
        spectrum=None,
        nullity=None,
        compatibility_threshold=None,
        linear_residual=None,
        residual_ratio=None,
        group_residuals=None,
        worst_group=None,
        worst_index=None,
        linear_components=None,
    )
    try:
        # Only the demonstrated prefix is rolled out at the initial point.
        # The proposed prefix enters its derivative through (p1 - p0).
        anchor = prefix_dyn.path(x0, p0)[-1]
        system = BoundedSystem(
            dyn, anchor, anchor, expert, None, "lift", opt, prefix_dyn=prefix_dyn
        )
        system.source = (x0, p0, p1)
        h, dh = system.prefix(0.0, tangent=True)
        z = system.linearize(h, system.expert, dh)
        rhs = -z.dh_end
        threshold = opt.compatibility_tol * max(1.0, inf(rhs))
        result["compatibility_threshold"] = threshold
        factor = system.factor(z)
        result.update(factor.summary)
        try:
            sol = factor.solve(rhs, z.mixed, compatibility_tol=opt.compatibility_tol)
        except Failure as err:
            if err.reason != "incompatible":
                raise
            # Reconstruct the rejected tangent solely to inspect its components.
            # Keep the original rejection and never pass a velocity to the teacher.
            result["reason"] = err.reason
            sol = factor.solve(rhs, z.mixed, compatibility_tol=float("inf"))
        residual = factor.D @ sol.velocity - rhs
        groups = {name: inf(residual[idx]) for name, idx in GROUPS.items()}
        result.update(
            linear_residual=sol.residual,
            residual_ratio=sol.residual / threshold,
            group_residuals=groups,
            linear_components=residual.tolist(),
            worst_group=max(groups, key=groups.get) if sol.residual else None,
            worst_index=int(np.argmax(np.abs(residual))) if sol.residual else None,
        )
    except Failure as err:
        result.update(reason=err.reason, **failure_detail(err))
    except (FloatingPointError, np.linalg.LinAlgError) as err:
        result.update(reason=type(err).__name__, detail=str(err))
    return result
