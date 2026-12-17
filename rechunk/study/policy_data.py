"""Single-demonstration actions for policy supervision, separate from dynamics pairs."""

from dataclasses import dataclass

import numpy as np

from ..pusht.records import Episode
from ..pusht.sim import SUCCESS


@dataclass(frozen=True)
class PolicyDemonstration:
    """Keep the original transition-complete reference for teacher supervision."""

    reference: Episode
    actions: np.ndarray

    @property
    def obs(self):
        return self.reference.obs

    def __post_init__(self):
        n = len(self.reference.actions)
        if (
            self.actions.shape not in ((n, 2), (n + 1, 2))
            or (self.reference.condition == "native" and len(self.actions) != n)
            or not np.array_equal(self.actions[:n], self.reference.actions)
            or not np.isfinite(self.actions).all()
            or np.any((self.actions < 0) | (self.actions > 512))
        ):
            raise ValueError("Invalid policy targets or changed reference prefix")
        self.actions.flags.writeable = False


def _public_actions(ep, recorded, applied, recorded_coverage, replay_coverage):
    """Preserve the last real command, stopping at the first study success."""
    if (
        recorded.ndim != 2
        or recorded.shape[1] != 2
        or len(applied) > len(recorded)
        or not np.array_equal(applied, recorded[: len(applied)])
    ):
        raise ValueError("Applied targets disagree with the public demonstration")
    stop = len(applied)
    for coverage, length in (
        (recorded_coverage, len(recorded)),
        (replay_coverage, len(applied) + 1),
    ):
        if coverage.shape != (length,) or not np.isfinite(coverage).all():
            raise ValueError("Invalid audited coverage timeline")
        hits = np.flatnonzero(coverage >= SUCCESS)
        if len(hits):
            # Observation j follows commands 0 through j-1.
            stop = min(stop, int(hits[0]))
    if min(stop, len(recorded) - 1) != len(ep.actions):
        raise ValueError("Policy and audited reference cutoffs disagree")
    return recorded[:stop]


def policy_demonstration(ds, ep):
    """Read only the selected episode from the already verified Data store."""
    if ep.id not in ds.refs or ep.condition != ds.condition:
        raise ValueError("Policy demonstration must match the selected reference")
    if ep.condition == "native":
        return PolicyDemonstration(ep, ep.actions)
    if ep.condition != "public":
        raise ValueError("Unknown reference condition")
    # Data.reference exposes only transitions with a successor. Policy targets
    # need the recorded commands themselves, including the last pre-step row.
    with (
        np.load(ds.root / "dataset" / f"episodes/{ep.id}.npz", allow_pickle=False) as raw,
        np.load(ds.audit_dir / f"traces/{ep.id}.npz", allow_pickle=False) as audit,
    ):
        actions = _public_actions(
            ep,
            raw["actions"],
            audit["applied"],
            audit["recorded_coverage"],
            audit["replay_coverage"],
        )
    return PolicyDemonstration(ep, actions)
