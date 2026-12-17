"""Synthetic window indices and file layouts only. No replay or training."""

from types import SimpleNamespace

import numpy as np
import pytest

from rechunk.pusht.records import Episode
from rechunk.study.coordinates import Scale, policy_windows, transitions
from rechunk.study.policy_data import PolicyDemonstration, _public_actions, policy_demonstration


def _episode(n, condition="public"):
    return Episode(
        3,
        np.arange(5 * (n + 1), dtype=float).reshape(-1, 5),
        np.arange(2 * n, dtype=float).reshape(-1, 2),
        np.zeros(n + 1, bool),
        condition=condition,
    )


def test_last_target_used_only_for_action_supervision(tmp_path):
    ep = _episode(17)
    actions = np.vstack((ep.actions, [300.0, 410.0]))
    store = SimpleNamespace(
        root=tmp_path, audit_dir=tmp_path / "audit", refs=[ep.id], condition="public"
    )
    (store.root / "dataset/episodes").mkdir(parents=True)
    (store.audit_dir / "traces").mkdir(parents=True)
    np.savez(store.root / "dataset/episodes/3.npz", actions=actions)
    np.savez(
        store.audit_dir / "traces/3.npz",
        applied=actions,
        recorded_coverage=np.zeros(18),
        replay_coverage=np.r_[np.zeros(18), 0.96],
    )
    demo = policy_demonstration(store, ep)
    h, chunks = policy_windows(demo, 16)
    assert h.shape == (3, 12) and chunks.shape == (3, 16, 2)
    for t in range(3):
        np.testing.assert_array_equal(h[t], ep.history(t))
        np.testing.assert_array_equal(chunks[t], actions[t : t + 16])
    assert demo.obs is ep.obs and len(ep.actions) == 17
    assert not demo.actions.flags.writeable
    np.testing.assert_array_equal(Scale.fit([demo]).center[-2:], actions.mean(axis=0))
    _, u, y, _ = transitions(ep, 1)
    np.testing.assert_array_equal(u[-1, 0], actions[-2])
    np.testing.assert_array_equal(y[-1], ep.obs[-1])
    with pytest.raises(ValueError, match="successors"):
        transitions(demo, 1)
    store.refs = []
    with pytest.raises(ValueError, match="selected"):
        policy_demonstration(store, ep)


def test_exactly_one_chunk_uses_reset_without_padding():
    ep = _episode(15)
    with pytest.raises(ValueError, match="No complete"):
        policy_windows(ep, 16)
    demo = PolicyDemonstration(ep, np.vstack((ep.actions, [31, 32])))
    h, chunks = policy_windows(demo, 16)
    np.testing.assert_array_equal(h, ep.history(0)[None])
    np.testing.assert_array_equal(chunks, demo.actions[None])


@pytest.mark.parametrize("source", ["recorded", "replay"])
def test_first_success_caps_policy_even_on_equality(source):
    ep = _episode(16)
    actions = np.vstack((ep.actions, [320, 340], [321, 345]))
    rec = np.zeros(18)
    replay = np.r_[np.zeros(18), 0.98]
    (rec if source == "recorded" else replay)[16] = 0.95
    kept = _public_actions(ep, actions, actions, rec, replay)
    np.testing.assert_array_equal(kept, ep.actions)
    with pytest.raises(ValueError, match="cutoffs"):
        _public_actions(_episode(17), actions, actions, rec, replay)


def test_early_native_stop_and_mismatched_target():
    ep = _episode(16)
    recorded = np.vstack((ep.actions, [39, 41], [40, 42]))
    applied = recorded[:16].copy()
    rec = np.zeros(18)
    replay = np.r_[np.zeros(16), 0.97]
    np.testing.assert_array_equal(_public_actions(ep, recorded, applied, rec, replay), ep.actions)
    applied[-1] += 1
    with pytest.raises(ValueError, match="disagree"):
        _public_actions(ep, recorded, applied, rec, replay)


def test_native_demonstration_already_includes_the_terminal_observation():
    ep = _episode(16, condition="native")
    store = SimpleNamespace(refs=[ep.id], condition="native")
    demo = policy_demonstration(store, ep)
    assert demo.actions is ep.actions
    h, chunks = policy_windows(demo, 16)
    assert len(h) == len(chunks) == 1
    with pytest.raises(ValueError, match="Invalid policy"):
        PolicyDemonstration(ep, np.vstack((ep.actions, [100, 200])))
