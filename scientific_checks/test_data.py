"""User only. Requires pinned Push-T extras, with separate staged-data checks."""

import os
from pathlib import Path

import numpy as np
import pytest

from rechunk.io import read_json
from rechunk.pusht import Data, Sim, branch
from rechunk.pusht.audit import check_timing, phase_windows
from rechunk.pusht.records import continuous, wrap
from rechunk.pusht.sim import GOAL, coverage


def test_angle_path_and_raw_coverage():
    crossing = np.array([3.11, 3.14, -3.12, -3.11, 3.14])
    assert np.max(np.abs(np.diff(continuous(crossing)))) < 0.05
    np.testing.assert_allclose(wrap(continuous(crossing)), wrap(crossing), atol=1e-14)
    assert coverage(np.array([0, 0, *GOAL])) == pytest.approx(1, abs=1e-13)
    assert coverage(np.array([0, 0, 0, 0, 0])) == 0


def test_online_history_and_checkpoint_initialization():
    a = Sim({"seed": 17, "legacy": True})
    np.testing.assert_array_equal(a.history, np.r_[a.obs, a.obs, a.obs[:2]])
    for target in ([240, 150], [240, 165]):
        prev = a.obs
        a.step(target)
        np.testing.assert_array_equal(a.history, np.r_[prev, a.obs, target])
    b = Sim.restore(a.checkpoint())
    assert b.state() == a.state()
    for target in ([300, 250], [285, 230]):
        if not a.done:
            a.step(target)
            b.step(target)
            assert b.state() == a.state()


@pytest.fixture(scope="module")
def prepared():
    root = Path(os.environ.get("RECHUNK_DATA", "data/pusht"))
    if not (root / "SELECTED.json").is_file():
        pytest.skip("Run data prepare, audit and select, then rerun the recorded tests")
    return Data(root)


def test_recorded_timing_and_unpadded_windows(prepared):
    for i in prepared.train + prepared.val:
        ep = prepared.episode(i)
        with np.load(prepared.root / f"dataset/episodes/{i}.npz", allow_pickle=False) as data:
            assert len(ep.obs) == len(data["actions"])
            assert len(ep.obs) == len(ep.actions) + 1
            timing, _ = check_timing(ep.obs, data["actions"])
            assert timing.max() <= prepared.cfg["tolerance"]["timing_px"]
            np.testing.assert_array_equal(ep.history(1), np.r_[ep.obs[0], ep.obs[1], ep.actions[0]])
    for i in prepared.refs:
        ep = prepared.reference(i)
        for times in ep.phases.values():
            assert times and all(0 < t <= len(ep.actions) - 20 for t in times)
        assert all(t + 8 <= len(ep.actions) for t in ep.anchors.values())
        with np.load(prepared.audit_dir / f"traces/{i}.npz", allow_pickle=False) as trace:
            phases, anchors, _ = phase_windows(
                ep.replay_obs, ep.contact, trace["replay_coverage"][: len(ep.obs)], prepared.cfg
            )
            assert phases == ep.phases and anchors == ep.anchors


def test_recorded_policy_targets_through_final_action(prepared):
    from rechunk.study.coordinates import policy_windows
    from rechunk.study.policy_data import policy_demonstration

    for i in prepared.refs:
        ep = prepared.reference(i)
        demo = policy_demonstration(prepared, ep)
        horizon = prepared.cfg["H"]
        report = read_json(prepared.audit_dir / f"traces/{i}.json")
        n = len(ep.actions)
        if ep.condition == "public":
            with np.load(prepared.root / f"dataset/episodes/{i}.npz", allow_pickle=False) as raw:
                # The last target has no public successor. It is still a valid
                # action label unless a prior observation was already successful.
                with np.load(prepared.audit_dir / f"traces/{i}.npz", allow_pickle=False) as audit:
                    hits = np.flatnonzero(audit["replay_coverage"] >= 0.95)
                    end = int(hits[0])
                    if report["recorded_success_step"] is not None:
                        end = min(end, report["recorded_success_step"])
                assert end in (n, n + 1)
                np.testing.assert_array_equal(demo.actions, raw["actions"][:end])
        else:
            np.testing.assert_array_equal(demo.actions, ep.actions)
        h, chunks = policy_windows(demo, horizon)
        assert len(h) == len(chunks) == len(demo.actions) - horizon + 1
        np.testing.assert_array_equal(h[-1], ep.history(len(chunks) - 1))
        np.testing.assert_array_equal(chunks[-1], demo.actions[-horizon:])
        assert len(ep.obs) == n + 1


def test_recorded_reset_and_contact_reconstruction(prepared):
    for i in prepared.refs:
        ep = prepared.reference(i)
        report = read_json(prepared.audit_dir / f"traces/{i}.json")
        if prepared.condition == "public":
            assert report["reset_verified_against_public"]
        assert report["eligible"] and report["successful"] and report["branch_probe"]["passed"]
        start = branch(ep, 0)
        np.testing.assert_allclose(start.obs, ep.replay_obs[0], rtol=0, atol=1e-9)
        t = min(report["branch_probe"]["t"], len(ep.actions) - 1)
        a = branch(ep, t)
        b = Sim.restore(a.checkpoint())
        for j in range(t, min(t + 8, len(ep.actions))):
            a.step(ep.actions[j])
            b.step(ep.actions[j])
            np.testing.assert_allclose(a.history, ep.physical_history(j + 1), rtol=0, atol=1e-9)
            np.testing.assert_allclose(a.history, b.history, rtol=0, atol=1e-9)
            assert a.contact == b.contact == ep.contact[j + 1]
            assert a.n_contacts == b.n_contacts and a.done == b.done
            assert a.reward == pytest.approx(b.reward, abs=1e-12)


def test_controlled_zero_and_pairing(prepared):
    from rechunk.design import resolve
    from rechunk.study.coordinates import Scale
    from rechunk.study.evaluate import handoff

    cfg = resolve("pilot")
    ep = prepared.reference(prepared.refs[0])
    t = next(iter(ep.anchors.values()))
    zero = dict(t=t, kind="controlled", offset=[0.0, 0.0])
    start = handoff(ep, zero, cfg, None, Scale.fit([ep]))
    assert start["outcome"] == "transferred"
    np.testing.assert_allclose(start["state"]["history"], ep.physical_history(t + 4), atol=1e-9)
    pert = handoff(ep, dict(zero, offset=[1.0, -0.5]), cfg, None, Scale.fit([ep]))
    a, b = [Sim.restore(pert["checkpoint"]) for _ in range(2)]
    assert a.state() == b.state() == pert["state"]
    np.testing.assert_array_equal(a.history[-2:], pert["applied"][-1])
    for u in ep.actions[t + 4 : t + 8]:
        if not a.done:
            a.step(u)
            b.step(u)
            assert a.state() == b.state()
