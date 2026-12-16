"""One-episode arrays and timeline conventions. No simulator dependency."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from rechunk.io import atomic, read_json

from .manifest import audited, check_files, dataset, load_selection


def wrap(x):
    return (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi


def continuous(raw_angles):
    """Match the online lift, starting at the principal representative."""
    a = np.asarray(raw_angles, dtype=np.float64)
    return np.cumsum(np.r_[wrap(a[0]), wrap(np.diff(a))])


def save_arrays(path: Path, **arrays):
    with atomic(path) as tmp:
        np.savez_compressed(tmp, **arrays)


@dataclass(frozen=True)
class Episode:
    id: int
    obs: np.ndarray
    actions: np.ndarray
    contact: np.ndarray
    phases: dict[str, list[int]] = field(default_factory=dict)
    anchors: dict[str, int] = field(default_factory=dict)
    reset: dict = field(default_factory=dict)
    replay_obs: np.ndarray | None = None
    replay_contact: np.ndarray | None = None
    condition: str = "public"

    def __post_init__(self):
        n = len(self.actions)
        if (
            self.obs.shape != (n + 1, 5)
            or self.actions.shape != (n, 2)
            or self.contact.shape != (n + 1,)
            or not np.isfinite(self.obs).all()
            or not np.isfinite(self.actions).all()
            or np.any((self.actions < 0) | (self.actions > 512))
        ):
            raise ValueError(f"Bad Push-T record for episode {self.id}")
        if self.replay_obs is not None and self.replay_obs.shape != self.obs.shape:
            raise ValueError("Invalid reference replay length")
        for a in (self.obs, self.actions, self.contact, self.replay_obs, self.replay_contact):
            if a is not None:
                a.flags.writeable = False

    def history(self, t: int):
        if not 0 <= t <= len(self.actions):
            raise IndexError(t)
        if t == 0:
            return np.r_[self.obs[0], self.obs[0], self.obs[0, :2]]
        return np.r_[self.obs[t - 1], self.obs[t], self.actions[t - 1]]

    def physical_history(self, t: int):
        if self.replay_obs is None or not 1 <= t <= len(self.actions):
            raise ValueError("Need a reference and an actual preceding command")
        return np.r_[self.replay_obs[t - 1], self.replay_obs[t], self.actions[t - 1]]


class Data:
    """Immutable WM and selected reference views on a single checked export."""

    def __init__(self, root: Path):
        self.root = Path(root)
        selection = load_selection(self.root)
        ds = dataset(self.root)
        self.train = selection["train"]
        self.val = selection["val"]
        self.refs = selection["refs"]
        self.anchors = selection["anchors"]
        self.fingerprint = selection["fingerprint"]
        self.condition = selection["condition"]
        self.cfg = ds["identity"]["cfg"]
        audit = audited(self.root, ds, self.condition, verify_files=False)
        self.audit_dir = self.root / "audit" / self.condition
        required = [f"traces/{i}.{ext}" for i in self.refs for ext in ("json", "npz")]
        check_files(self.audit_dir, {f: audit["identity"]["files"][f] for f in required})

    @lru_cache(maxsize=256)
    def episode(self, i: int) -> Episode:
        """Always return only original transitions, including for native selections."""
        if i not in self.train and i not in self.val:
            raise KeyError(i)
        with np.load(self.root / "dataset" / f"episodes/{i}.npz", allow_pickle=False) as data:
            # Final applied target has no recorded successor in this export.
            return Episode(i, data["obs"], data["actions"][:-1], data["contact"])

    @lru_cache(maxsize=12)
    def reference(self, i: int) -> Episode:
        if i not in self.refs:
            raise KeyError(f"Episode {i} is outside the frozen reference manifest")
        report = read_json(self.audit_dir / f"traces/{i}.json")
        if not report["eligible"] or report["anchors"] != self.anchors[str(i)]:
            raise ValueError("Reference eligibility or anchors changed")
        with np.load(self.audit_dir / f"traces/{i}.npz", allow_pickle=False) as trace:
            n = report["transitions"]
            replay = trace["replay_obs"][: n + 1]
            contact = trace["pusher_contact"][: n + 1]
            applied = trace["applied"][:n]
            if self.condition == "public":
                ep = self.episode(i)
                if not np.array_equal(applied, ep.actions[:n]):
                    raise ValueError("Replay commands do not match the recorded trajectory")
                obs = ep.obs[: n + 1]
            else:
                obs = replay
            return Episode(
                i,
                obs,
                applied,
                contact,
                report["phases"],
                report["anchors"],
                report["reset"],
                replay,
                contact,
                self.condition,
            )
