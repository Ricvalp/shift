"""One fixed native demonstration, frozen proposal bank and paired handoffs."""

from itertools import product

import mujoco as mj
import numpy as np

from rechunk.io import seed

from . import panda
from . import study_policy as policy
from .study_protocol import EVAL

K, B = panda.EXECUTE, panda.HORIZON


def reference():
    with np.load(panda.DATA / "panda.npz", allow_pickle=False) as data:
        ref = {k: data[k][0] for k in (*panda.STATE_FIELDS, "target")}
    # Use applied increments so the clean controls reach the recorded targets.
    ref["u"] = np.diff(ref["ctrl"], axis=0) / policy.STEP_SIZE
    policy.windows(ref)
    return ref


def native(m, ref, t):
    return panda.restore(m, {k: a[None] for k, a in ref.items()}, 0, t)


def lateral(m, ref, t, prefix, xy_mm):
    """Minimum-norm servo bias with zero requested angular displacement.

    These are *requested* offsets over K commands. Servo dynamics, clipping and
    contact determine the actual displacement at handoff.
    """
    d = native(m, ref, t)
    jac = np.empty((6, m.nv))
    mj.mj_jacSite(m, d, jac[:3], jac[3:], d.site("gripper").id)
    j = jac[:, :7]
    bias = j.T @ np.linalg.solve(
        j @ j.T + 1e-4 * np.eye(6), np.r_[np.asarray(xy_mm) * 0.001, np.zeros(4)]
    )
    u = prefix.copy()
    u[:, :7] += bias / (policy.STEP_SIZE * K)
    return np.clip(u, -1, 1)


def gripper_shift(m, ref, q, state):
    d = native(m, ref, q)
    before = d.site("gripper").xpos.copy()
    d.qpos[:] = state["qpos"]
    mj.mj_forward(m, d)
    return 1000 * (d.site("gripper").xpos - before)


def learner(ref, net, t, n, key):
    obs = policy.observation(ref, t, {k: ref[k][t] for k in panda.STATE_FIELDS})
    return policy.sample(net, np.repeat(obs[None], n, axis=0), key)[:, :K]


def proposals(m, ref, net, fit, cfg):
    for phase, times in cfg["train_times"].items():
        for t in times:
            batch = learner(ref, net, t, cfg["train_draws"], seed("panda-train", fit, t))
            for i, raw in enumerate(batch):
                rng = np.random.default_rng(seed("panda-offset", fit, t, i))
                angle = rng.uniform(-np.pi, np.pi)
                xy = (
                    cfg["radius_mm"]
                    * np.sqrt(rng.random())
                    * np.array([np.cos(angle), np.sin(angle)])
                )
                for kind, offset in [("natural", np.zeros(2)), ("assisted", xy)]:
                    u = lateral(m, ref, t, raw, offset)
                    yield dict(
                        id=f"s{fit}-t{t}-{i}-{kind}",
                        phase=phase,
                        kind=kind,
                        t=t,
                        q=t + K,
                        requested_mm=offset,
                        prefix=u,
                    )


def handoffs(m, ref, net, fit, cfg):
    n = cfg["eval_draws"]
    initial = {k: ref[k][0] for k in panda.STATE_FIELDS}
    for i in range(n):
        yield dict(
            id=f"reset-{i}",
            kind="reset",
            phase="reset",
            q=0,
            draw=i,
            dx_mm=None,
            dy_mm=None,
            shift_mm=np.zeros(3),
            prefix=[],
            state=initial,
        )
    for phase, t in EVAL.items():
        fresh = learner(ref, net, t, n, seed("panda-fresh", fit, t))
        for dx, dy in [*product(cfg["grid_mm"], repeat=2), (None, None)]:
            kind = "natural" if dx is None else "controlled"
            for i in range(n):
                u = fresh[i] if dx is None else lateral(m, ref, t, ref["u"][t : t + K], (dx, dy))
                state = policy.make_handoff(m, ref, t, u)
                yield dict(
                    id=f"{phase}-{kind}-{dx}-{dy}-{i}",
                    kind=kind,
                    phase=phase,
                    q=t + K,
                    draw=i,
                    dx_mm=dx,
                    dy_mm=dy,
                    shift_mm=gripper_shift(m, ref, t + K, state),
                    prefix=u,
                    state=state,
                )
