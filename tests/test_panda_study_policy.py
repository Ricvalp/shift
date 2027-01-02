"""Invented examples. No simulator, recordings or training jobs are needed."""

from types import SimpleNamespace as Record

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
pytest.importorskip("torch")

from experiments.panda import study_policy as policy  # noqa: E402


@pytest.fixture
def ref():
    n = 151
    qpos = np.zeros((n, 16))
    qpos[:, 9:12] = np.arange(n)[:, None] * [0.001, -0.002, 0.003]
    # A 90 degree rotation about the world z-axis in MuJoCo's wxyz order.
    qpos[:, [12, 15]] = np.sqrt(0.5)
    u = np.random.default_rng(42).uniform(-1, 1, (n - 1, 8))
    return dict(
        target=np.array([0.6, 0.1, 0.3]),
        qpos=qpos,
        qvel=np.zeros((n, 15)),
        ctrl=0.04 * np.vstack((np.zeros(8), np.cumsum(u, axis=0))),
        qacc_warmstart=np.zeros((n, 15)),
        u=u,
    )


def test_whole_windows_use_observed_state_and_applied_increments(ref):
    obs, chunks = policy.windows(ref)
    assert obs.shape == (143, 51) and chunks.shape == (143, 8, 8)
    for t in (0, 70, 142):
        state = {k: ref[k][t].copy() for k in policy.panda.STATE_FIELDS}
        np.testing.assert_array_equal(chunks[t], ref["u"][t : t + 8])
        np.testing.assert_array_equal(obs[t, :3], state["qpos"][9:12])
        np.testing.assert_array_equal(obs[t, 3:5], ref["qpos"][0, 9:11])
        np.testing.assert_array_equal(obs[t, 5:8], ref["target"])
        assert obs[t, 8] == t / 150
        np.testing.assert_array_equal(obs[t, -14:-6], state["ctrl"])
        np.testing.assert_allclose(obs[t, -6:], [0, 1, 0, -1, 0, 0], atol=1e-14)
        state["qpos"][12:16] *= -1
        state["qacc_warmstart"][:] = np.nan  # Solver history is privileged.
        context = dict(qpos=ref["qpos"][:1], target=ref["target"])
        np.testing.assert_array_equal(obs[t], policy.observation(context, t, state))
    ref["u"][0, 0] += 0.01
    with pytest.raises(ValueError, match="applied servo increments"):
        policy.windows(ref)


@pytest.mark.parametrize("key, value", [("qpos", 0), ("ctrl", np.nan), ("qvel", np.inf)])
def test_invalid_observations_rejected(ref, key, value):
    state = {k: ref[k][0] for k in policy.panda.STATE_FIELDS}
    state[key][:] = value
    with pytest.raises((ValueError, FloatingPointError)):
        policy.observation(ref, 0, state)


def test_hold_includes_both_endpoints_and_lift_precedes_drop():
    qpos = np.zeros((6, 14, 16))
    target = np.tile([0, 0, 0.25], (len(qpos), 1))
    qpos[:, :, 9:12] = target[:, None]
    qpos[0, -11, 9] = 0.031
    qpos[1, -12, 9] = 0.031
    qpos[2, -1, 9] = 0.031
    qpos[3, -11:, 9] = 0.03
    qpos[3, 0, 11] = 0.03
    qpos[4, 1, 11] = 0.05
    qpos[5, 0, 9] = 1.01
    contact = np.zeros((*qpos.shape[:2], 2), dtype=bool)
    contact[0, 0, 0], contact[0, 1, 1] = True, True
    contact[3, 0] = True
    contact[4, 3] = True
    rows = policy.scores(dict(qpos=qpos, contact=contact, target=target))
    assert [r["success"] for r in rows] == [False, True, False, True, True, False]
    assert not rows[0]["grasp"] and rows[0]["final_error_m"] == 0
    assert rows[3]["inherited_grasp"] and not rows[3]["bilateral_lift"]
    assert rows[3]["lift"] and not rows[3]["inherited_lift"] and not rows[3]["drop"]
    assert rows[4]["drop"] and rows[4]["bilateral_lift"]
    assert not rows[5]["valid"]


def test_finger_contact_requires_active_compression_on_the_cube(monkeypatch):
    m = Record(
        geom=lambda name: Record(id={"box": 0}[name]),
        body=lambda name: Record(id={"left_finger": 1, "right_finger": 2}[name]),
        geom_bodyid=[0, 1, 1, 2, 3],
    )
    pairs = [(0, 1), (2, 0), (0, 3), (0, 3), (4, 3), (0, 4)]
    d = Record(contact=[Record(geom=pair, efc_address=0) for pair in pairs])
    d.contact[3].efc_address = -1
    force = [1.0, 2.0, -1.0, 4.0, 1.0, 3.0]

    def read_force(m, d, i, out):
        out[0] = force[i]

    monkeypatch.setattr(mj, "mj_contactForce", read_force)
    np.testing.assert_array_equal(policy._finger_forces(m, d), [3.0, 0.0])
    np.testing.assert_array_equal(policy.finger_contacts(m, d), [True, False])
    d.contact[3].efc_address = 1
    assert policy.finger_contacts(m, d).all()


def test_native_command_accumulates_and_saturates(monkeypatch):
    m = Record(actuator_ctrlrange=np.tile([-0.01, 0.04], (8, 1)))
    d = Record(ctrl=np.zeros(8), warning=Record(number=np.zeros(7)))
    calls = []
    monkeypatch.setattr(mj, "mj_step", lambda m, d, nstep: calls.append(nstep))
    monkeypatch.setattr(mj, "mj_forward", lambda m, d: calls.append("forward"))
    for _ in range(2):
        policy.native_step(m, d, np.array([1.0, -1.0, 0.25, 0.0] * 2))
    np.testing.assert_allclose(d.ctrl, [0.04, -0.01, 0.02, 0.0] * 2, atol=1e-15, rtol=0)
    assert calls == [4, "forward", 4, "forward"]
    with pytest.raises(ValueError, match="bounded"):
        policy.native_step(m, d, np.full(8, 1.1))
    d.warning.number[3] = 1
    with pytest.raises(FloatingPointError, match="warnings"):
        policy.native_step(m, d, np.zeros(8))


def test_incomplete_or_unpaired_handoffs_rejected(ref):
    for starts in ([], [{"q": 141}], [{"q": 1}, {"q": 2}]):
        with pytest.raises(ValueError):
            policy.evaluate(None, ref, None, starts, 1)
