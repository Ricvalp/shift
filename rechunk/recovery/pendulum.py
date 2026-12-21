"""Continuous swing-up, experiment 1A. State is (unwrapped angle, angular velocity).

The simulator and its tangent share the same discrete RK4 map. Angles start
near zero (hanging down). Actions are held for DT, with no hidden clipping in
the map or its derivative. Callers constrain applied actions to [-3, 3].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DT = 0.02
G = 9.81
STATE_SCALE = np.array([1.0, np.sqrt(G)])
ACTION_LIMIT = 3.0
ANGLE = 0
DEFAULTS = {
    "frames": 500,
    "historical_starts": None,
    "wm_width": 512,
    "wm_epochs": 100,
    "wm_updates": None,
    "batch": 512,
    "wm_lr": 0.001,
    "bc_width": 128,
    "bc_epochs": 100,
    "bc_lr": 0.001,
    "unroll": 8,
    "random_segment": 16,
}


def _inputs(x, u):
    x, u = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if x.shape[-1:] != (2,) or u.shape[-1:] != (1,):
        raise ValueError("Expected pendulum states (...,2) and actions (...,1)")
    shape = np.broadcast_shapes(x.shape[:-1], u.shape[:-1])
    if not (np.isfinite(x).all() and np.isfinite(u).all()):
        raise FloatingPointError("Nonfinite pendulum state or action")
    if x.shape[:-1] != shape:
        x = np.broadcast_to(x, (*shape, 2))
    if u.shape[:-1] != shape:
        u = np.broadcast_to(u, (*shape, 1))
    return x, u


def _advance(x, u, tangent):
    x, u = _inputs(x, u)
    dt = DT / 2
    # Propagate the tangent columns for theta_0, omega_0 and the held action.
    # Shape (...,2,4): the first column contains the primal state.
    if tangent:
        eye = np.broadcast_to(np.eye(2, 3), (*x.shape, 3))
        state = np.concatenate((x[..., None], eye), axis=-1)
    else:
        state = x[..., None]

    def rates(y):
        q = y[..., 0, 0]
        v = np.empty_like(y)
        v[..., 0, :] = y[..., 1, :]
        v[..., 1, 0] = u[..., 0] - G * np.sin(q)
        if tangent:
            v[..., 1, 1:] = (-G * np.cos(q))[..., None] * y[..., 0, 1:]
            v[..., 1, 3] += 1
        return v

    with np.errstate(over="raise", invalid="raise"):
        for _ in range(2):
            k1 = rates(state)
            k2 = rates(state + (dt / 2) * k1)
            k3 = rates(state + (dt / 2) * k2)
            k4 = rates(state + dt * k3)
            state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


def exact_step(x, u):
    return _advance(x, u, False)[..., 0]


def exact_jac(x, u):
    p = _advance(x, u, True)
    return p[..., 1:3], p[..., 3:4]


def refined(x0, actions):
    """Independent adaptive integration, restarting at every control knot."""
    from scipy.integrate import solve_ivp

    x = np.asarray(x0, dtype=np.float64)
    u = np.asarray(actions, dtype=np.float64)
    if x.shape != (2,) or u.ndim != 2 or u.shape[1] != 1:
        raise ValueError("refined requires one state (2,) and commands (steps,1)")
    if not (np.isfinite(x).all() and np.isfinite(u).all()):
        raise FloatingPointError("Nonfinite pendulum replay input")
    trajectory = [x]
    for action in u[:, 0]:
        sol = solve_ivp(
            lambda t, z, action=action: (z[1], action - G * np.sin(z[0])),
            (0, DT),
            trajectory[-1],
            method="RK45",
            rtol=1e-10,
            atol=1e-12,
        )
        if not sol.success or not np.isfinite(sol.y[:, -1]).all():
            raise FloatingPointError(f"Refined pendulum integration failed: {sol.message}")
        trajectory.append(sol.y[:, -1])
    return np.stack(trajectory)


def one_step(x0, target, epsilon, envelope):
    """Conservative one-step reachability check for the discrete ground truth.

    The action Lipschitz bound in the scaled state metric applies to the two
    RK4 substeps (derivation in docs/pendulum_model.md). A missed grid point
    alone does not establish infeasibility.
    """
    x0, target = np.asarray(x0, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if x0.shape != (2,) or target.shape != (2,) or not np.isfinite(target).all():
        raise ValueError("one_step expects two finite pendulum states")
    if not (np.isfinite(epsilon) and epsilon >= 0 and np.isfinite(envelope) and envelope > 0):
        raise ValueError("Invalid pendulum endpoint tolerance or velocity envelope")

    grid = np.linspace(-ACTION_LIMIT, ACTION_LIMIT, 6001)
    step = np.max(np.diff(grid))
    lipschitz = DT * np.exp(np.sqrt(G) * DT) / np.sqrt(G)

    def miss(states):
        delta = states - target
        angle = np.arctan2(np.sin(delta[..., 0]), np.cos(delta[..., 0]))
        return np.hypot(angle, delta[..., 1] / STATE_SCALE[1])

    end = exact_step(x0, grid[:, None])
    errors = miss(end)
    best = int(errors.argmin())
    # Give rounding a margin. This is a conservative numerical test, not
    # interval arithmetic. The lower bound relaxes the velocity envelope.
    margin = 1e-10 + 64 * np.finfo(float).eps * max(abs(x0).max(), abs(target).max())
    lower = max(0.0, errors[best] - lipschitz * step / 2 - margin)
    status = "infeasible" if lower > epsilon else "unresolved"
    if abs(x0[1]) <= envelope and abs(end[best, 1]) <= envelope and errors[best] <= epsilon:
        fine = refined(x0, grid[best : best + 1, None])[-1]
        if abs(fine[1]) <= envelope and miss(fine) <= epsilon:
            status = "witness"
    return {
        "one_step_status": status,
        "one_step_lower_bound": float(lower),
        "one_step_min_error": float(errors[best]),
        "one_step_best_action": float(grid[best]),
        "one_step_lipschitz": float(lipschitz),
    }


def expert(x):
    """Energy shaping away from the top, then the corrected CCIL LQR law."""
    q, w = np.moveaxis(np.asarray(x, dtype=np.float64), -1, 0)
    delta = q % (2 * np.pi) - np.pi
    energy_error = 0.5 * w**2 - G * (1.0 + np.cos(q))
    a = np.where(np.abs(delta) < 0.1, -20.11 * delta - 7.08 * w, -w * energy_error)
    return np.clip(a, -ACTION_LIMIT, ACTION_LIMIT)[..., None]


def _stream(seed, salt):
    return np.random.default_rng(np.random.SeedSequence([seed, salt]))


def _ids(count, seed):
    """Match the 8+2 episode selection, then extend the training set by prefix."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive number of pendulum training episodes")
    perm = _stream(seed, 9).permutation(100)
    split = np.random.default_rng(seed).permutation(10)
    val_ids = np.sort(perm[split[:2]])
    train_ids = np.concatenate(
        (np.sort(perm[split[2:]]), perm[10:], np.arange(100, max(100, count + 2)))
    )
    return train_ids[:count], val_ids


def _starts(seed, ids, path):
    # A fixed ordering makes every larger cohort a strict extension. If
    # historical starts are supplied, draw any extras from a separate stream.
    n = max(100, 1 + ids.max())
    initial = _stream(seed, 7).uniform([-1.0, -0.5], [1.0, 0.5], (n, 2))
    if path is not None:
        starts = np.load(Path(path), allow_pickle=False)
        if not isinstance(starts, np.ndarray) or starts.shape != (100, 2):
            raise ValueError("historical_starts must be a (100,2) NumPy .npy of (theta,omega)")
        if starts.dtype.kind != "f" or not np.isfinite(starts).all():
            raise ValueError("Invalid pendulum initial states")
        if np.any(np.abs(starts) > np.array([1.0, 0.5])):
            raise ValueError("Historical starts must be in the CCIL reset range, theta in [-1,1]")
        initial[:100] = starts
        if len(np.unique(initial, axis=0)) != len(initial):
            raise ValueError("Duplicate initial states in demonstration pool")
    return initial[ids]


def _demonstrate(starts, steps, noise, seed):
    x = np.empty((len(starts), steps + 1, 2))
    x[:, 0] = starts
    u = np.empty((len(starts), steps, 1))
    # Draw once in episode-major order. Changing count or sigma preserves the
    # standard normal deviates associated with each shared episode.
    eps = _stream(seed, 10).normal(size=u.shape) if noise else None
    for t in range(steps):
        a = expert(x[:, t])
        if eps is not None:
            a = np.clip(a + noise * eps[:, t], -ACTION_LIMIT, ACTION_LIMIT)
        # Match the controller's applied-action storage convention.
        u[:, t] = a.astype(np.float32)
        x[:, t + 1] = exact_step(x[:, t], u[:, t])
    return x, u


def _random_segments(count, steps, segment, seed):
    """Independent short rollouts with broad initial states and random controls.

    Store actual successors separately. At segment boundaries the next input
    is a reset, and must never be treated as the outcome of an action.
    """
    if type(segment) is not int or segment < 1:
        raise ValueError("random_segment must be a positive integer")
    segments = (steps + segment - 1) // segment
    initial = _stream(seed, 11).uniform(
        [-np.pi, -3 * STATE_SCALE[1]], [np.pi, 3 * STATE_SCALE[1]], (count, segments, 2)
    )
    u = _stream(seed, 12).uniform(-ACTION_LIMIT, ACTION_LIMIT, (count, steps, 1))
    u = u.astype(np.float32).astype(np.float64)
    x = np.empty((count, steps + 1, 2))
    xn = np.empty((count, steps, 2))
    contiguous = np.ones((count, steps), dtype=bool)
    for t in range(steps):
        if t % segment == 0:
            x[:, t] = initial[:, t // segment]
            if t:
                contiguous[:, t - 1] = False
        xn[:, t] = exact_step(x[:, t], u[:, t])
        x[:, t + 1] = xn[:, t]
    return x, u, xn, contiguous


def data(cfg, count, noise, seed):
    """One budget cell. Validation always uses the same two clean episodes."""
    if type(cfg["frames"]) is not int or cfg["frames"] < 2:
        raise ValueError("frames must be an integer >= 2")
    steps = cfg["frames"] - 1
    train, val = _ids(count, seed)
    starts = _starts(seed, np.concatenate((train, val)), cfg["historical_starts"])
    vx, vu = _demonstrate(starts[count:], steps, 0, seed)
    if noise == "random":
        x, u, xn, contiguous = _random_segments(count, steps, cfg["random_segment"], seed)
    else:
        if not np.isfinite(noise) or noise < 0:
            raise ValueError("Action noise must be a nonnegative standard deviation or 'random'")
        x, u = _demonstrate(starts[:count], steps, noise, seed)
        xn = x[:, 1:]
        contiguous = np.ones((count, steps), dtype=bool)
    return {
        "train_ids": train,
        "val_ids": val,
        "x": x,
        "u": u,
        "x_next": xn,
        "valid_continuation": contiguous,
        "val_x": vx,
        "val_u": vu,
    }


def fit(cfg, data, kind, seed, device, out, log):
    from .pendulum_learning import fit as train

    return train(cfg, data, kind, seed, device, out, log)


def load(cfg, kind, out):
    from .pendulum_learning import load as reload

    return reload(cfg, kind, out)
