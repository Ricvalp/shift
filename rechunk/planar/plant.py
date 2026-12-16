"""Plant in metres, seconds and force units. Only the AD interface is standardized."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plant:
    dt: float = 0.05
    drag: float = 0.4
    position_scale: float = 1.0
    force_scale: float = 1.0

    @property
    def history_scale(self):
        return np.array([self.position_scale] * 8 + [self.force_scale] * 2)

    def torch_step(self, history, action):
        """One normalized transition. No clipping or obstacle dynamics."""
        import torch

        p = history[4:6] * self.position_scale
        v = (p - history[:2] * self.position_scale) / self.dt
        friction = 0.2 + self.drag * torch.sqrt(v @ v + 0.05**2)
        v_next = v + self.dt * (action * self.force_scale - friction * v)
        p_next = (p + self.dt * v_next) / self.position_scale
        return torch.cat((history[4:8], p_next, history[6:8], action))

    def rollout(self, h0, actions):
        h = np.empty((len(actions) + 1, 10), dtype=np.float64)
        h[0] = h0
        for j, u in enumerate(actions):
            x = h[j]
            vel = (x[4:6] - x[:2]) / self.dt
            v_next = vel + self.dt * (
                u - 0.2 * vel - self.drag * np.sqrt(vel @ vel + 0.05**2) * vel
            )
            p_next = x[4:6] + self.dt * v_next
            h[j + 1] = np.concatenate((x[4:8], p_next, x[6:8], u))
        if not np.all(np.isfinite(h)):
            raise FloatingPointError("nonfinite physical rollout")
        return h

    def inverse(self, previous, positions):
        """positions includes the current sample, previous supplies its velocity."""
        velocities = np.diff(np.vstack((previous, positions)), axis=0) / self.dt
        v = velocities[:-1]
        drag = self.drag * np.sqrt((v * v).sum(axis=1, keepdims=True) + 0.05**2) * v
        return np.diff(velocities, axis=0) / self.dt + 0.2 * v + drag


def clearance(points, radius):
    """Minimum signed node and segment clearances, including stationary segments."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        raise ValueError("at least two points required")
    e = np.diff(p, axis=0)
    d2 = (e * e).sum(axis=1)
    t = np.divide(-(p[:-1] * e).sum(axis=1), d2, out=np.zeros_like(d2), where=d2 > 0)
    foot = p[:-1] + np.clip(t, 0, 1)[:, None] * e
    nodes = float(np.min(np.linalg.norm(p, axis=1)) - radius)
    segments = float(np.min(np.linalg.norm(foot, axis=1)) - radius)
    return dict(
        node_clearance_m=nodes,
        clearance_m=min(nodes, segments),
        collision=min(nodes, segments) <= 0,
    )


def route(points, collision):
    """Separate collision and no/ambiguous crossing from signed single crossings."""
    p = np.asarray(points)
    nonzero = np.flatnonzero(np.abs(p[:, 0]) > 1e-10)
    crossings = []
    for i, j in zip(nonzero[:-1], nonzero[1:]):
        if p[i, 0] * p[j, 0] >= 0:
            continue
        if j == i + 1:
            t = -p[i, 0] / (p[j, 0] - p[i, 0])
            y = (1 - t) * p[i, 1] + t * p[j, 1]
            crossings.append(float(y))
        else:
            # At the waypoint the trajectory can lie on the centreline.
            crossings.append(float(p[i + 1, 1]))
    ambiguous = len(crossings) != 1 or abs(crossings[0]) < 1e-10
    label = (
        "collision"
        if collision
        else "ambiguous"
        if ambiguous
        else ("upper" if crossings[0] > 0 else "lower")
    )
    return dict(route=label, ambiguous_crossing=ambiguous, crossings_y_m=crossings)


def reference(cfg, plant, name):
    """Two minimum-jerk legs. The rollout, not the prescribed points, is used as data."""
    if name not in ("upper", "lower"):
        raise ValueError("unknown route")
    n = (cfg["steps"] - cfg["hold"]) // 2
    s = np.linspace(0, 1, n + 1)
    w = (10 * s**3 - 15 * s**4 + 6 * s**5)[:, None]
    start, way, goal = np.array([[-0.8, 0.0], [0.0, 0.5 if name == "upper" else -0.5], [0.8, 0.0]])
    path = np.vstack(
        (
            start + w * (way - start),
            way + w[1:] * (goal - way),
            np.tile(goal, (cfg["hold"], 1)),
        )
    )
    forces = plant.inverse(start, path)
    history = plant.rollout(np.concatenate((start, goal, start, goal, [0.0, 0.0])), forces)
    positions = history[:, 4:6]
    checks = clearance(positions, cfg["disk_radius_m"])
    checks.update(route(positions, checks["collision"]))
    checks.update(
        final_error_m=float(np.linalg.norm(positions[-1] - goal)),
        speed_m_s=float(np.linalg.norm(positions[-1] - positions[-2]) / plant.dt),
        peak_force=float(np.max(np.abs(forces))),
        replay_error_m=float(np.max(np.linalg.norm(positions - path, axis=1))),
    )
    gates = dict(
        replay=checks["replay_error_m"] <= cfg["demo_replay_tol_m"],
        clearance=checks["clearance_m"] >= cfg["minimum_demo_clearance_m"],
        speed=checks["speed_m_s"] < 0.05,
        final=checks["final_error_m"] < 0.03,
        bounds=checks["peak_force"] <= cfg["force_limit"],
        route=checks["route"] == name,
    )
    reasons = [key for key, ok in gates.items() if not ok]
    return dict(
        name=name,
        h=history,
        p_desired=path,
        forces=forces,
        checks=checks,
        valid=not reasons,
        failures=reasons,
    )
