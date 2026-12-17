"""Raw Push-T units are pixels, radians, seconds and absolute targets."""

from dataclasses import dataclass
import numpy as np


def wrapped(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass(frozen=True)
class Scale:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, episodes):
        eps = list(episodes)
        obs = np.vstack([ep.obs for ep in eps])
        act = np.vstack([ep.actions for ep in eps])
        mu = np.r_[obs.mean(0), act.mean(0)]
        sd = np.r_[obs.std(0), act.std(0)]
        if not np.isfinite(np.r_[mu, sd]).all():
            raise ValueError("Invalid training data")
        return cls(mu, np.where(sd > 1e-6, sd, 1.0))

    def json(self):
        return dict(center=self.center.tolist(), scale=self.scale.tolist())

    @classmethod
    def load(cls, d):
        return cls(np.asarray(d["center"]), np.asarray(d["scale"]))

    def _affine(self, x, indices, inv):
        mu, sd = self.center[indices], self.scale[indices]
        return np.asarray(x) * sd + mu if inv else (np.asarray(x) - mu) / sd

    def o(self, x, inv=False):
        return self._affine(x, slice(5), inv)

    def a(self, x, inv=False):
        return self._affine(x, slice(5, None), inv)

    def h(self, x, inv=False):
        return self._affine(x, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6], inv)


def errors(h, ref, scale):
    """Pose-only normalized RMS plus separated raw current-state/history errors."""
    e = np.array(h, dtype=float) - np.asarray(ref)
    e[..., [4, 9]] = wrapped(e[..., [4, 9]])

    def norm(x):
        return np.linalg.norm(x, axis=-1)

    velocity = (e[..., 5:10] - e[..., :5]) / 0.1
    # Wrap the two increments independently before comparing angular velocities.
    x, y = np.asarray(h), np.asarray(ref)
    velocity[..., 4] = (wrapped(x[..., 9] - x[..., 4]) - wrapped(y[..., 9] - y[..., 4])) / 0.1
    return dict(
        pusher_px=norm(e[..., 5:7]),
        object_px=norm(e[..., 7:9]),
        rad=abs(e[..., 9]),
        pusher_px_s=norm(velocity[..., :2]),
        object_px_s=norm(velocity[..., 2:4]),
        rad_s=abs(velocity[..., 4]),
        target_px=norm(e[..., 10:]),
        pose_rms=np.sqrt(np.mean((e[..., :10] / np.tile(scale.scale[:5], 2)) ** 2, axis=-1)),
    )


def _history_chunks(ep, t, horizon):
    prior = ep.actions[t[t > 0] - 1]
    if t[0] == 0:
        prior = np.vstack((ep.obs[0, :2], prior))
    h = np.column_stack((ep.obs[np.maximum(0, t - 1)], ep.obs[t], prior))
    return h, ep.actions[t[:, None] + np.arange(horizon)]


def policy_windows(demo, horizon):
    """Every complete action chunk, including the reset and any final unpaired command."""
    if horizon <= 0 or len(demo.obs) not in (len(demo.actions), len(demo.actions) + 1):
        raise ValueError("Invalid policy timeline")
    t = np.arange(len(demo.actions) - horizon + 1)
    if not len(t):
        raise ValueError("No complete policy windows")
    return _history_chunks(demo, t, horizon)


def transitions(ep, horizon, reset=False):
    """Return only starts with a real observation through start+horizon."""
    if len(ep.obs) != len(ep.actions) + 1:
        raise ValueError("Dynamics transitions require recorded successors")
    t = np.arange(0 if reset else 1, len(ep.actions) - horizon + 1)
    if not len(t):
        return None
    h, u = _history_chunks(ep, t, horizon)
    return h, u, ep.obs[t + horizon], t
