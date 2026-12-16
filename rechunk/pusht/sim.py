"""Headless reproduction of the Diffusion Policy state-based Push-T plant.

See docs/data.md for pinned upstream semantics and the checks required before use.
A checkpoint encodes the entire sequence of applied controls since reset.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import version

import numpy as np

from .records import Episode, wrap

PYMUNK = "6.4.0"
SHAPELY = "2.0.7"
RADIUS = 15.0
DT = 0.01
SUBSTEPS = 10
SUCCESS = 0.95
GOAL = (256.0, 256.0, np.pi / 4)
BAR = [(-60, 30), (60, 30), (60, 0), (-60, 0)]
STEM = [(-15, 30), (-15, 120), (15, 120), (15, 30)]
OUTLINE = np.array(
    [(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)],
    dtype=np.float64,
)


def protocol():
    return {
        "pymunk": PYMUNK,
        "shapely": SHAPELY,
        "unit": "px, rad, s",
        "precision": "float64",
        "control_hz": 10,
        "substeps": SUBSTEPS,
        "dt_s": DT,
        "action": "absolute pusher target, [0,512]^2",
        "kp": 100,
        "kd": 20,
        "damping": 0.0,
        "walls": [5, 506],
        "wall_radius": 2,
        "pusher_radius": RADIUS,
        "bar": BAR,
        "stem": STEM,
        "mass": 1.0,
        "moment": "twice bar moment (upstream)",
        "cog": [0.0, 45.0],
        "goal": GOAL,
        "reset": "RandomState(seed), one physics substep",
        "native_success": "coverage > 0.95",
        "study_success": "coverage >= 0.95",
        "reward": "clip(coverage / 0.95, 0, 1)",
        "checkpoint": "rebuild by replay from reset only",
    }


@lru_cache(maxsize=1)
def _check_versions():
    for package, expected in (("pymunk", PYMUNK), ("shapely", SHAPELY)):
        if version(package) != expected:
            raise RuntimeError(f"Replay requires {package}=={expected}")


def _polygon(pose):
    from shapely.geometry import Polygon

    x, y, angle = pose
    c, s = np.cos(angle), np.sin(angle)
    return Polygon(OUTLINE @ [[c, s], [-s, c]] + [x, y])


@lru_cache(maxsize=1)
def _goal_polygon():
    return _polygon(GOAL)


def coverage(observation):
    """Raw intersection area divided by goal area, before reward normalization."""
    goal = _goal_polygon()
    ratio = float(goal.intersection(_polygon(observation[2:5])).area / goal.area)
    if not np.isfinite(ratio) or not 0 <= ratio <= 1 + 1e-12:
        raise ArithmeticError(f"Invalid geometric coverage {ratio}")
    return ratio


def geometric_contact(obs):
    """Fallback only for exports with no recorded collision channel."""
    x = obs[:, 0] - obs[:, 2]
    y = obs[:, 1] - obs[:, 3]
    c, s = np.cos(obs[:, 4]), np.sin(obs[:, 4])
    dx = x * c + y * s
    dy = y * c - x * s

    def distance(half_width, low, high):
        return np.hypot(dx - np.clip(dx, -half_width, half_width), dy - np.clip(dy, low, high))

    return np.minimum(distance(60, 0, 30), distance(15, 30, 120)) <= RADIUS


def initial_pose(seed):
    rng = np.random.RandomState(seed)
    return [
        int(rng.randint(50, 450)),
        int(rng.randint(50, 450)),
        int(rng.randint(100, 400)),
        int(rng.randint(100, 400)),
        float(rng.randn() * 2 * np.pi - np.pi),
    ]


class Sim:
    """A fresh simulator initialized exclusively by a documented reset seed."""

    def __init__(self, reset: dict):
        _check_versions()
        import pymunk as pm

        if type(reset["seed"]) is not int or type(reset["legacy"]) is not bool:
            raise ValueError("Invalid Push-T reset")
        self.reset = dict(reset)
        self.initial = initial_pose(reset["seed"])
        self.space = world = pm.Space()
        world.gravity = (0, 0)
        world.damping = 0
        edges = [
            ((5, 506), (5, 5)),
            ((5, 5), (506, 5)),
            ((506, 5), (506, 506)),
            ((5, 506), (506, 506)),
        ]
        world.add(*(pm.Segment(world.static_body, a, b, 2) for a, b in edges))
        self.pusher = pm.Body(body_type=pm.Body.KINEMATIC)
        self.pusher.position = (256, 400)
        circle = pm.Circle(self.pusher, RADIUS)
        world.add(self.pusher, circle)
        # Match the benchmark's moment even though the two rectangles differ.
        self.block = pm.Body(1, 2 * pm.moment_for_poly(1, BAR))
        bar, stem = pm.Poly(self.block, BAR), pm.Poly(self.block, STEM)
        self.block.center_of_gravity = (bar.center_of_gravity + stem.center_of_gravity) / 2
        self.block.position = (256, 300)
        self.block.angle = 0
        world.add(self.block, bar, stem)

        # The public counter includes wall collisions. Keep the pusher-T
        # channel separately, for phase extraction and contact comparisons.
        counts = self._counts = [0, 0]

        def contact(arbiter, _space, _data):
            points = len(arbiter.contact_point_set.points)
            counts[0] += points
            if circle in arbiter.shapes and (bar in arbiter.shapes or stem in arbiter.shapes):
                counts[1] += points

        self._handler = world.add_collision_handler(0, 0)
        self._handler.post_solve = contact
        self.pusher.position = self.initial[:2]
        if self.reset["legacy"]:
            self.block.position = self.initial[2:4]
            self.block.angle = self.initial[4]
        else:
            self.block.angle = self.initial[4]
            self.block.position = self.initial[2:4]
        world.step(DT)
        self.t = 0
        self._actions = []
        self._observe(previous=None, target=None)

    def _observe(self, previous, target):
        old_angle = 0.0 if previous is None else previous[4]
        angle = old_angle + wrap(self.block.angle - old_angle)
        self.obs = np.array([*self.pusher.position, *self.block.position, angle], dtype=np.float64)
        if not np.isfinite(self.obs).all():
            raise ArithmeticError("Nonfinite Push-T observation")
        if previous is None:
            previous, target = self.obs, self.obs[:2]
        self.history = np.r_[previous, self.obs, target]
        self.obs.flags.writeable = False
        self.history.flags.writeable = False
        self.contact = self._counts[1] > 0
        self.n_contacts = (self._counts[0] + SUBSTEPS - 1) // SUBSTEPS
        self.coverage = coverage(self.obs)
        self.reward = float(np.clip(self.coverage / SUCCESS, 0, 1))
        self.done = self.coverage > SUCCESS

    def step(self, action):
        if self.done:
            raise RuntimeError("Attempt to step beyond native success")
        target = np.asarray(action, dtype=np.float64)
        if (
            target.shape != (2,)
            or not np.isfinite(target).all()
            or np.any((target < 0) | (target > 512))
        ):
            raise ValueError("Apply valid absolute pusher targets. Replay never clips controls.")
        self._counts[:] = [0, 0]
        for _ in range(SUBSTEPS):
            velocity = np.asarray(self.pusher.velocity, dtype=np.float64)
            accel = 100 * (target - self.pusher.position) - 20 * velocity
            self.pusher.velocity = tuple(velocity + DT * accel)
            self.space.step(DT)
        self.t += 1
        self._actions.append(target.tolist())
        self._observe(previous=self.obs, target=target)

    def state(self) -> dict:
        """For logging, never a stand-alone state restoration format."""
        return {
            "reset": self.reset.copy(),
            "initial_pose": self.initial.copy(),
            "t": self.t,
            "history": self.history.tolist(),
            "obs": self.obs.tolist(),
            "pusher_velocity": list(self.pusher.velocity),
            "block_velocity": list(self.block.velocity),
            "block_angular_velocity": self.block.angular_velocity,
            "block_angle_native": self.block.angle,
            "contact": self.contact,
            "n_contacts": self.n_contacts,
            "reward": self.reward,
            "coverage": self.coverage,
            "done": self.done,
        }

    def checkpoint(self):
        return {"reset": self.reset.copy(), "actions": [a.copy() for a in self._actions]}

    @classmethod
    def restore(cls, checkpoint):
        sim = cls(checkpoint["reset"])
        for action in checkpoint["actions"]:
            sim.step(action)
        return sim


def branch(ep: Episode, t: int) -> Sim:
    """Rebuild from reset and check against the saved replay, never paste a pose."""
    if ep.replay_obs is None or ep.replay_contact is None or not 0 <= t <= len(ep.actions):
        raise ValueError("Need a replay-audited reference and a valid observation index")
    sim = Sim(ep.reset)
    for j in range(t + 1):
        if j:
            sim.step(ep.actions[j - 1])
        discrepancy = np.max(np.abs(sim.obs - ep.replay_obs[j]))
        if discrepancy > ep.reset["branch_absolute"] or sim.contact != ep.replay_contact[j]:
            raise RuntimeError(f"Replay drift at episode {ep.id}, step {j}: {discrepancy}")
    return sim
