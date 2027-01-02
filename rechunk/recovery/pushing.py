"""A planar rigid T pushed by a velocity controlled circular tool.

All public functions use SI units. The object consists of nine equal disks
fixed to a massless frame. Each disk contributes its own inertia and contact
force. This is an independent, compliant-contact task.
"""

from __future__ import annotations

import numpy as np

from ..io import seed as stream

DT = 0.05
SUBSTEPS = 4
H = DT / SUBSTEPS
STEPS = 96
ANGLE = 4
ACTION_LIMIT = 0.25
# pusher x,y; object COM x,y, unwrapped angle; object vx,vy,omega.
STATE_SCALE = np.array([0.10, 0.10, 0.10, 0.10, 1.0, 0.20, 0.20, 2.0])
RADIUS = 0.035
PUSHER_RADIUS = 0.035
CENTERS = np.array([(i, 1) for i in range(-2, 3)] + [(0, -i) for i in range(4)]) * 0.04
CENTERS -= CENTERS.mean(axis=0)
MASS = 1.0
INERTIA = MASS * (np.mean(np.sum(CENTERS**2, axis=1)) + RADIUS**2 / 2)
STIFFNESS = 700.0
COMPLIANCE_WIDTH = 0.001
DAMPING = 3.0
MU = 0.42
SLIP_SCALE = 0.08
DECAY = np.exp(-H * np.array([9.0, 9.0, 11.0]))
IMPULSE = H / np.array([MASS, MASS, INERTIA])

DEFAULTS = {
    "wm_episodes": 128,
    "val_episodes": 32,
    "wm_steps": 10_000,
    "wm_width": 128,
    "wm_batch": 128,
    "wm_lr": 7e-4,
    "wm_horizon": 8,
    "wm_eval_every": 250,
}


def _inputs(x, u):
    x, u = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if x.shape[-1:] != (8,) or u.shape[-1:] != (2,):
        raise ValueError("pushing expects (...,8) states and (...,2) velocities")
    shape = np.broadcast_shapes(x.shape[:-1], u.shape[:-1])
    return np.broadcast_to(x, (*shape, 8)), np.broadcast_to(u, (*shape, 2))


def _geometry(x):
    cos, sin = np.cos(x[..., 4:5]), np.sin(x[..., 4:5])
    rx = CENTERS[:, 0] * cos - CENTERS[:, 1] * sin
    ry = CENTERS[:, 0] * sin + CENTERS[:, 1] * cos
    dx = x[..., 2:3] - x[..., 0:1] + rx
    dy = x[..., 3:4] - x[..., 1:2] + ry
    # Regularize only the direction singularity at fully coincident centers.
    d = np.sqrt(dx**2 + dy**2 + 1e-18)
    return rx, ry, d, dx / d, dy / d


def penetration(x):
    """Signed deepest overlap (metres). Positive inside contact."""
    return RADIUS + PUSHER_RADIUS - _geometry(np.asarray(x))[2].min(axis=-1)


def contact(x):
    return penetration(x) > 0.0


def _wrench(x, u, jac):
    """Total force, torque and optionally their local 3x10 differential."""
    rx, ry, d, nx, ny = _geometry(x)
    depth = np.maximum(0.0, RADIUS + PUSHER_RADIUS - d)
    if not np.any(depth):
        shape = x.shape[:-1]
        return np.zeros((*shape, 3)), np.zeros((*shape, 3, 10)) if jac else None
    # Contact point on the moving disk surface, relative to the body COM.
    cx, cy = rx - RADIUS * nx, ry - RADIUS * ny
    w = x[..., 7:8]
    vx = u[..., 0:1] - x[..., 5:6] + w * cy
    vy = u[..., 1:2] - x[..., 6:7] - w * cx
    vn, vt = vx * nx + vy * ny, vy * nx - vx * ny
    # C² onset. The dashpot multiplies the spring and cannot produce attraction.
    soft = depth**2 / (depth**2 + COMPLIANCE_WIDTH**2)
    spring = STIFFNESS * depth * soft
    z = 1.0 + DAMPING * vn
    root = np.sqrt(z**2 + 0.01)
    factor = 0.5 * (z + root)
    fn = spring * factor
    slip = np.tanh(vt / SLIP_SCALE)
    ft = MU * slip * fn
    fx, fy = fn * nx - ft * ny, fn * ny + ft * nx
    wrench = np.stack((fx, fy, cx * fy - cy * fx), axis=-1).sum(axis=-2)
    if not jac:
        return wrench, None

    # Last dimension indexes perturbations of (x, u). Differentiate in
    # independent substep coordinates, including motion of the contact point.
    px, py, qx, qy, theta, bx, by, omega, ux, uy = np.eye(10)
    drx, dry = -ry[..., None] * theta, rx[..., None] * theta
    ddx, ddy = qx - px + drx, qy - py + dry
    nx, ny = nx[..., None], ny[..., None]
    dd = nx * ddx + ny * ddy
    dnx = (ddx - nx * dd) / d[..., None]
    dny = (ddy - ny * dd) / d[..., None]
    dcx, dcy = drx - RADIUS * dnx, dry - RADIUS * dny
    dvx = ux - bx + w[..., None] * dcy + cy[..., None] * omega
    dvy = uy - by - w[..., None] * dcx - cx[..., None] * omega
    dvn = nx * dvx + ny * dvy + vx[..., None] * dnx + vy[..., None] * dny
    dvt = nx * dvy - ny * dvx + vy[..., None] * dnx - vx[..., None] * dny
    stiffness = STIFFNESS * soft * (3 - 2 * soft)
    dfn = -(stiffness * factor)[..., None] * dd + (fn * DAMPING / root)[..., None] * dvn
    dft = MU * (slip[..., None] * dfn + ((1 - slip**2) * fn / SLIP_SCALE)[..., None] * dvt)
    dfx = nx * dfn + fn[..., None] * dnx - ny * dft - ft[..., None] * dny
    dfy = ny * dfn + fn[..., None] * dny + nx * dft + ft[..., None] * dnx
    dtau = dcx * fy[..., None] - dcy * fx[..., None] + cx[..., None] * dfy - cy[..., None] * dfx
    return wrench, np.stack((dfx, dfy, dtau), axis=-2).sum(axis=-3)


def _step(x, u, jac, *, trace=None):
    """Optionally record each physical substep for swept obstacle checks."""
    x, u = _inputs(x, u)
    tangent = np.broadcast_to(np.eye(10), (*x.shape[:-1], 10, 10)) if jac else None
    for _ in range(SUBSTEPS):
        wrench, local = _wrench(x, u, jac)
        v = x[..., 5:] * DECAY + wrench * IMPULSE
        x = np.concatenate((x[..., :2] + H * u, x[..., 2:5] + H * v, v), axis=-1)
        if trace is not None:
            trace.append(x)
        if jac:
            dp = tangent[..., :2, :] + H * tangent[..., 8:, :]
            dv = DECAY[:, None] * tangent[..., 5:8, :] + IMPULSE[:, None] * (local @ tangent)
            dq = tangent[..., 2:5, :] + H * dv
            tangent = np.concatenate((dp, dq, dv, tangent[..., 8:, :]), axis=-2)
    if not np.isfinite(x).all() or (jac and not np.isfinite(tangent).all()):
        raise FloatingPointError("Nonfinite planar pushing transition")
    return x, tangent


def exact_step(x, u):
    """Dynamics on applied velocities. Enforce action limits outside the map."""
    return _step(x, u, False)[0]


def exact_jac(x, u):
    """Jacobians of the complete discrete control step in SI coordinates."""
    j = _step(x, u, True)[1]
    return j[..., :8, :8], j[..., :8, 8:]


def _commands(t):
    # Straight approach, then arc, brake, retreat. Knots are in control steps.
    return np.stack(
        (
            np.interp(t, [0, 7, 45, 54, 59, 67, 74, 95], [0.07, 0.17, 0.17, 0.10, 0, -0.10, 0, 0]),
            np.interp(t, [0, 24, 42, 55, 59, 95], [0, 0, 0.05, 0.03, 0, 0]),
        ),
        axis=-1,
    )


def _reference():
    state = np.array([-0.26, 0.025, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return state, _commands(np.arange(STEPS))


GOAL = np.array([0.23, 0.02, -1.2])
POS_TOLERANCE = 0.02
ANGLE_TOLERANCE = 0.15


def goal_error(x, goal):
    """Dimensionless pose miss. Both tolerances must be satisfied."""
    dq = np.asarray(x)[..., 2:5] - np.asarray(goal)
    angular = np.abs(np.arctan2(np.sin(dq[..., 2]), np.cos(dq[..., 2])))
    return np.maximum(
        np.linalg.norm(dq[..., :2], axis=-1) / POS_TOLERANCE, angular / ANGLE_TOLERANCE
    )


def success(x, goal):
    return goal_error(x, goal) <= 1.0


def _variations(count, seed, split):
    """Reference plus random initial conditions and smooth control variation.

    Separate streams per split and episode keep the data nested as the budget
    grows. Never select dynamics windows or entire episodes by realized success.
    """
    starts, commands = [], []
    for i in range(count):
        state, u = _reference()
        if split != "train" or i:
            rng = np.random.default_rng(stream("pushing", seed, split, i))
            state[:2] += rng.uniform([-0.03, -0.07], [0.03, 0.04])
            state[2:4] += rng.uniform(-0.02, 0.02, 2)
            state[4] = rng.uniform(-0.3, 0.3)
            knots = np.linspace(0, STEPS - 1, num=17)
            deviations = rng.normal(0, 0.045, (2, len(knots)))
            u += np.stack([np.interp(np.arange(STEPS), knots, y) for y in deviations], axis=1)
            u = np.clip(u, -ACTION_LIMIT, ACTION_LIMIT)
        starts.append(state)
        commands.append(u)
    u = np.stack(commands)
    x = np.empty((count, STEPS + 1, 8))
    x[:, 0] = np.stack(starts)
    for t in range(STEPS):
        x[:, t + 1] = exact_step(x[:, t], u[:, t])
    return x, u


def data(cfg, seed):
    for name in ("wm_episodes", "val_episodes"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    x, u = _variations(cfg["wm_episodes"], seed, "train")
    val_x, val_u = _variations(cfg["val_episodes"], seed, "validation")
    if not success(x[0, -1], GOAL):
        raise ValueError("Nominal demonstration did not reach the fixed pose")
    return {"x": x, "u": u, "val_x": val_x, "val_u": val_u, "goal": GOAL.copy()}


def fit(cfg, data, kind, seed, device, out, log):
    from .pushing_learning import fit as train

    return train(cfg, data, kind, seed, device, out, log)


def load(cfg, kind, out):
    from .pushing_learning import load as reload

    return reload(cfg, kind, out)
