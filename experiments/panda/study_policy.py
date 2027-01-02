"""Single-reference Panda flow policy and native, paired 20 ms evaluations.

A policy predicts normalized increments of the eight servo setpoints. Only the
native handoff uses the complete simulator snapshot. The policy observes the
clock, measured pose, velocities, actuator targets and fixed task context.
"""

from copy import deepcopy

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rechunk.io import seed as rng_key

from . import panda
from .flow import FlowPolicy

STEP_SIZE = 0.04
BATCH = 256
LR = 0.001
EULER_STEPS = 12
HOLD_FRAMES = 11  # 10 intervals of 20 ms, including both endpoints
HOLD_RADIUS = 0.03
LIFT_HEIGHT = 0.10
DROP_HEIGHT = 0.05

# Lower bounds on standard deviations. Nearly constant channels on a single
# clean grasp can vary substantially during recovery. Use the same units in
# every post-training arm, regardless of which proposals its teacher accepted.
OBS_FLOOR = np.array(
    [0.02] * 8
    + [0.10] * 5  # cube, original XY, target, phase and harmonics
    + [0.10] * 7
    + [0.01] * 2  # robot positions
    + [0.50] * 7
    + [0.05] * 2
    + [0.10] * 3
    + [1.0] * 3  # velocities
    + [0.10] * 7
    + [0.01]  # servo targets
    + [0.20] * 6,  # rotation columns
    dtype=np.float32,
)
ACTION_FLOOR = 0.05


def observation(ref, t, state):
    """Build a single vector or a batch without revealing the future or solver history."""
    pos, vel, ctrl = (np.asarray(state[k]) for k in ("qpos", "qvel", "ctrl"))
    shape = pos.shape[:-1]
    if pos.shape != (*shape, 16) or vel.shape != (*shape, 15) or ctrl.shape != (*shape, 8):
        raise ValueError("Invalid Panda observation shapes")
    xyz = pos[..., 9:12]
    task = panda.observe(
        t,
        xyz,
        np.broadcast_to(ref["qpos"][0, 9:12], xyz.shape),
        np.broadcast_to(ref["target"], xyz.shape),
    )
    quat = pos[..., 12:16].reshape(-1, 4)
    if not np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Invalid cube quaternion")
    # MuJoCo orders quaternions w,x,y,z. The first two rotation columns
    # encode SO(3) continuously and are identical for q and -q.
    matrices = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    orientation = matrices.transpose(0, 2, 1)[:, :2].reshape(*shape, 6)
    result = np.concatenate((task, pos[..., :9], vel, ctrl, orientation), axis=-1)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite Panda observation")
    return result


def windows(ref):
    """Use all complete H-command windows, each beginning at its pre-action state."""
    h, length = panda.HORIZON, panda.STEPS - panda.HORIZON + 1
    ctrl = np.asarray(ref["ctrl"], dtype=np.float64)
    u = np.asarray(ref["u"], dtype=np.float64)
    if ctrl.shape != (panda.STEPS + 1, 8) or u.shape != (panda.STEPS, 8):
        raise ValueError("Incomplete Panda reference or wrong actuator count")
    if np.max(np.abs(u)) > 1 or not np.allclose(
        np.diff(ctrl, axis=0) / STEP_SIZE, u, atol=1e-12, rtol=0
    ):
        raise ValueError("Reference labels must be the normalized applied servo increments")
    states = {k: ref[k][:length] for k in ("qpos", "qvel", "ctrl")}
    obs = observation(ref, np.arange(length), states)
    chunks = np.lib.stride_tricks.sliding_window_view(u, h, axis=0).swapaxes(1, 2).copy()
    return obs, chunks


def _network(clean, seed):
    # Initialize on CPU without changing the caller's global RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        net = FlowPolicy(clean)
    net.scale.copy_(torch.maximum(net.scale, torch.from_numpy(OBS_FLOOR)))
    net.spread.clamp_min_(ACTION_FLOOR)
    return net


def load(ref, weights, device):
    net = _network(windows(ref), 0)
    net.load_state_dict(weights)
    if any(not torch.isfinite(v).all() for v in net.state_dict().values()):
        raise FloatingPointError("Nonfinite policy checkpoint")
    if (net.scale <= 0).any() or (net.spread <= 0).any():
        raise ValueError("Invalid policy normalization")
    return net.to(device).eval().requires_grad_(False)


def _normalized(net, examples):
    obs, u = examples
    n = len(obs)
    if (
        n == 0
        or np.shape(obs) != (n, len(OBS_FLOOR))
        or np.shape(u) != (n, panda.HORIZON, 8)
        or not np.isfinite(obs).all()
        or not np.isfinite(u).all()
        or np.max(np.abs(u)) > 1
    ):
        raise ValueError("Invalid Panda policy training pairs")
    x, y = (torch.as_tensor(a, dtype=torch.float32, device=net.center.device) for a in examples)
    return (x - net.center) / net.scale, ((y - net.offset) / net.spread).flatten(1)


def train(ref, extra, seed, steps, device, log, parent=None):
    """Fit BC or clone a frozen parent and restart Adam with paired random draws."""
    if steps < 1 or (parent is None and extra is not None):
        raise ValueError("Corrections require a frozen parent and a positive training budget")
    clean = windows(ref)
    net = _network(clean, seed) if parent is None else deepcopy(parent)
    net.to(device).train().requires_grad_(True)
    base = _normalized(net, clean)
    added = base if extra is None else _normalized(net, extra)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    # Pool sizes vary. Keep new draws for clean rows, Gaussian noise and
    # flow times independent of all proposal sampling.
    phase = "base" if parent is None else "post"
    clean_rng, added_rng, flow_rng = [
        torch.Generator(device=device).manual_seed(rng_key("panda", seed, phase, stream))
        for stream in ("clean", "added", "flow")
    ]
    losses = np.empty(steps, dtype=float)
    start = 0
    for step in range(1, steps + 1):
        a = torch.randint(len(base[0]), (BATCH // 2,), generator=clean_rng, device=device)
        b = torch.randint(len(added[0]), (BATCH // 2,), generator=added_rng, device=device)
        x, y = (torch.cat((p[a], q[b])) for p, q in zip(base, added, strict=True))
        noise = torch.randn(y.shape, generator=flow_rng, device=device)
        t = torch.rand((BATCH, 1), generator=flow_rng, device=device)
        v = net.velocity(net.context(x), (1 - t) * noise + t * y, t)
        loss = (v - (y - noise)).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Panda flow loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses[step - 1] = loss.item()
        if step == 1 or step % 100 == 0 or step == steps:
            log(
                step,
                dict(
                    flow_mse=float(losses[start:step].mean()),
                    grad_norm=norm.item(),
                    lr=LR,
                    examples=step * BATCH,
                    added_examples=0 if extra is None else step * BATCH // 2,
                ),
            )
            start = step
    return net.eval().requires_grad_(False), losses


@torch.no_grad()
def sample(net, obs_batch, seed):
    """Deterministic policy sampling for a given fit, trial ordering and replan seed."""
    device = net.center.device
    x = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
    if x.ndim != 2 or x.shape[1] != len(OBS_FLOOR) or not torch.isfinite(x).all():
        raise ValueError("Invalid Panda policy observations")
    context = net.context((x - net.center) / net.scale)
    rng = torch.Generator(device=device).manual_seed(seed)
    y = torch.randn((len(x), *net.shape), generator=rng, device=device).flatten(1)
    for i in range(EULER_STEPS):
        t = y.new_full((len(x), 1), i / EULER_STEPS)
        y = y + net.velocity(context, y, t) / EULER_STEPS
    actions = net.offset + net.spread * y.reshape(-1, *net.shape)
    if not torch.isfinite(actions).all():
        raise FloatingPointError("Nonfinite Panda policy sample")
    return actions.clamp(-1, 1).double().cpu().numpy()


def _restore(m, ref, t, state):
    """Restore a pre-command snapshot including the solver's acceleration history."""
    if (
        not isinstance(t, (int, np.integer))
        or not 0 <= t <= panda.STEPS
        or not np.isclose(4 * m.opt.timestep, 0.02, rtol=0, atol=1e-15)
    ):
        raise ValueError("Expected a valid Panda step at 20 ms per command")
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.time = 4 * m.opt.timestep * t
    d.mocap_pos[0] = ref["target"]
    for field in panda.STATE_FIELDS:
        if np.shape(state[field]) != getattr(d, field).shape or not np.isfinite(state[field]).all():
            raise ValueError(f"Invalid restored state field {field}")
        getattr(d, field)[:] = state[field]
    mj.mj_forward(m, d)
    if np.any(d.warning.number):
        raise FloatingPointError(f"MuJoCo warnings on restore {d.warning.number}")
    return d


def native_step(m, d, u):
    """Apply one normalized increment, saturate servo targets, then take four substeps."""
    u = np.asarray(u, dtype=float)
    if u.shape != (8,) or not np.isfinite(u).all() or np.max(np.abs(u)) > 1:
        raise ValueError("Expected eight bounded servo increments")
    d.ctrl[:] = np.clip(d.ctrl + STEP_SIZE * u, *m.actuator_ctrlrange.T)
    mj.mj_step(m, d, nstep=4)
    mj.mj_forward(m, d)
    # MuJoCo can automatically reset an unstable simulation to a finite state.
    # Never score a silently reset rollout as an ordinary attempt.
    if np.any(d.warning.number):
        raise FloatingPointError(f"MuJoCo warnings during native replay {d.warning.number}")


def make_handoff(m, ref, t, prefix):
    """Restore the shared source and apply the requested normalized commands exactly once."""
    if t < 0 or t + len(prefix) > panda.STEPS:
        raise ValueError("Prefix exceeds the reference")
    d = _restore(m, ref, t, {k: ref[k][t] for k in panda.STATE_FIELDS})
    for u in prefix:
        native_step(m, d, u)
    return {k: getattr(d, k).copy() for k in panda.STATE_FIELDS}


def _finger_forces(m, d):
    """Sum compressive normal forces over every collision geom on each finger."""
    box = m.geom("box").id
    finger_bodies = (m.body("left_finger").id, m.body("right_finger").id)
    result = np.zeros(2)
    force = np.empty(6)
    for i, contact in enumerate(d.contact):
        a, b = contact.geom
        if contact.efc_address < 0 or box not in (a, b):
            continue
        body = m.geom_bodyid[b if a == box else a]
        if body in finger_bodies:
            mj.mj_contactForce(m, d, i, force)
            if not np.isfinite(force[0]):
                raise FloatingPointError("Nonfinite cube contact force")
            result[finger_bodies.index(body)] += max(0.0, force[0])
    return result


def finger_contacts(m, d):
    return _finger_forces(m, d) > 0


def scores(paths):
    """Score only the trajectory at and after handoff. Retain all failed trials."""
    xyz = paths["qpos"][..., 9:12]
    contact = paths["contact"]
    if (
        xyz.ndim != 3
        or xyz.shape[2] != 3
        or xyz.shape[1] < HOLD_FRAMES
        or contact.shape != (*xyz.shape[:2], 2)
        or contact.dtype != np.bool_
        or paths["target"].shape != (len(xyz), 3)
    ):
        raise ValueError("Expected complete Panda trajectories and two finger contacts per frame")
    error = np.linalg.norm(xyz - paths["target"][:, None], axis=-1)
    if not np.isfinite(error).all():
        raise FloatingPointError("Nonfinite Panda trajectory")
    valid = (np.abs(xyz) <= 1).all(axis=(1, 2)) & (xyz[..., 2] >= 0).all(axis=1)
    bilateral = contact.all(axis=-1)
    high = xyz[..., 2] > LIFT_HEIGHT
    dropped = np.maximum.accumulate(high, axis=1) & (xyz[..., 2] <= DROP_HEIGHT)
    last = error[:, -HOLD_FRAMES:].max(axis=1)
    result = []
    for i in range(len(xyz)):
        result.append(
            dict(
                success=bool(valid[i] and last[i] <= HOLD_RADIUS),
                valid=bool(valid[i]),
                grasp=bool(bilateral[i].any()),
                lift=bool(high[i].any()),
                drop=bool(dropped[i].any()),
                bilateral_lift=bool((bilateral[i] & high[i]).any()),
                inherited_grasp=bool(bilateral[i, 0]),
                inherited_lift=bool(high[i, 0]),
                final_error_m=float(error[i, -1]),
                max_hold_error_m=float(last[i]),
            )
        )
    if "action" in paths:
        applied = np.diff(paths["ctrl"], axis=1) / STEP_SIZE
        for row, issued, actual in zip(result, paths["action"], applied, strict=True):
            row.update(
                command_bound_fraction=float(np.mean(np.abs(issued) == 1)),
                servo_clip_fraction=float(np.mean(np.abs(issued - actual) > 1e-12)),
            )
    return result


def evaluate(m, ref, net, starts, seed):
    """Paired native handoffs. Seed and row order give the same noise for each policy."""
    if not starts:
        raise ValueError("Empty evaluation group")
    q = starts[0]["q"]
    if any(s["q"] != q for s in starts) or q > panda.STEPS - HOLD_FRAMES + 1:
        raise ValueError("Expected the same handoff time and complete hold interval")
    robots = [_restore(m, ref, q, s) for s in starts]
    shape = (len(starts), panda.STEPS + 1 - q)
    paths = {k: np.empty((*shape, len(getattr(robots[0], k)))) for k in panda.STATE_FIELDS}
    paths["action"] = np.empty((len(starts), panda.STEPS - q, 8))
    paths["target"] = np.broadcast_to(ref["target"], (len(starts), 3)).copy()
    paths["finger_force"] = np.empty((*shape, 2))
    for j in range(shape[1]):
        t = q + j
        for field in panda.STATE_FIELDS:
            paths[field][:, j] = [getattr(d, field) for d in robots]
        paths["finger_force"][:, j] = [_finger_forces(m, d) for d in robots]
        if t == panda.STEPS:
            break
        if j % panda.EXECUTE == 0:
            inputs = observation(ref, t, {k: paths[k][:, j] for k in panda.STATE_FIELDS})
            chunk = sample(net, inputs, rng_key("panda-eval", seed, q, j))
        paths["action"][:, j] = chunk[:, j % panda.EXECUTE]
        for d, u in zip(robots, paths["action"][:, j], strict=True):
            native_step(m, d, u)
    if not all(np.isfinite(v).all() for v in paths.values()):
        raise FloatingPointError("Nonfinite Panda evaluation")
    paths["contact"] = paths["finger_force"] > 0
    return paths, scores(paths)
