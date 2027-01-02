"""Short, local CPU checks on a single archived recording. No study is launched."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from experiments.panda import panda  # noqa: E402
from experiments.panda import study_policy as policy  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    with np.load(panda.DATA / "panda.npz") as archive:
        data = {k: archive[k][0] for k in (*panda.STATE_FIELDS, "target")}
    data["u"] = np.clip(np.diff(data["ctrl"], axis=0) / 0.04, -1, 1)
    return data


@pytest.fixture(scope="module")
def model():
    return panda.model()


@pytest.mark.parametrize(("t", "grasp"), [(36, False), (70, True), (100, True)])
def test_handoff_matches_recorded_transition_and_contacts(ref, model, t, grasp):
    state = policy.make_handoff(model, ref, t, ref["u"][t : t + 4])
    for key in panda.STATE_FIELDS:
        np.testing.assert_allclose(state[key], ref[key][t + 4], atol=1e-10, rtol=0)
    d = policy._restore(model, ref, t + 4, state)
    np.testing.assert_array_equal(policy.finger_contacts(model, d), [grasp] * 2)


def test_base_is_frozen_and_same_examples_give_identical_continuations(ref):
    history = []

    def log(step, metrics):
        history.append((step, metrics))

    rng = torch.get_rng_state()
    base, _ = policy.train(ref, None, 42, 2, "cpu", log)
    before = {k: v.clone() for k, v in base.state_dict().items()}
    assert (base.scale >= torch.from_numpy(policy.OBS_FLOOR)).all()
    assert (base.spread >= policy.ACTION_FLOOR).all()
    bc, loss = policy.train(ref, None, 43, 2, "cpu", log, base)
    assert history[-1][1]["added_examples"] == 0
    clone = policy.load(ref, before, "cpu")
    obs, chunks = policy.windows(ref)
    aug, aug_loss = policy.train(ref, (obs, chunks), 43, 2, "cpu", log, clone)
    assert history[-1][1]["added_examples"] == policy.BATCH
    assert not base.training and all(not p.requires_grad for p in base.parameters())
    assert torch.equal(torch.get_rng_state(), rng)
    np.testing.assert_array_equal(loss, aug_loss)
    for k, v in before.items():
        assert torch.equal(v, base.state_dict()[k])
        assert torch.equal(bc.state_dict()[k], aug.state_dict()[k])
    assert not torch.equal(before["field.0.weight"], bc.state_dict()["field.0.weight"])
    sample = policy.sample(base, obs[:2], 10)
    assert sample.shape == (2, 8, 8) and np.abs(sample).max() <= 1
    np.testing.assert_array_equal(sample, policy.sample(clone, obs[:2], 10))
    assert not np.array_equal(sample, policy.sample(clone, obs[:2], 11))


def test_replan_from_paired_handoffs_and_truncate_last_chunk(ref, model, monkeypatch):
    # Feed recorded increments to the evaluator. This tests clock, ordering,
    # held-control timing, remainder handling and force scoring independently.
    q = 137
    starts = [dict(q=q, **{k: ref[k][q] for k in panda.STATE_FIELDS}) for _ in range(2)]
    calls = []

    def recorded(net, obs, seed):
        t = q + len(calls) * 4
        np.testing.assert_allclose(obs[:, 8], t / 150)
        calls.append(seed)
        chunk = np.zeros((2, 8, 8))
        count = min(panda.STEPS - t, 4)
        chunk[:, :count] = ref["u"][t : t + count]
        return chunk

    monkeypatch.setattr(policy, "sample", recorded)
    paths, rows = policy.evaluate(model, ref, None, starts, 103)
    assert len(set(calls)) == len(calls) == 4
    assert paths["qpos"].shape == (2, 14, 16) and paths["contact"].shape == (2, 14, 2)
    for i, row in enumerate(rows):
        np.testing.assert_array_equal(paths["action"][i], ref["u"][q:])
        for key in panda.STATE_FIELDS:
            np.testing.assert_allclose(paths[key][i], ref[key][q:], atol=1e-10, rtol=0)
        assert row["inherited_grasp"] and row["inherited_lift"] and not row["drop"]
        error = np.linalg.norm(ref["qpos"][-11:, 9:12] - ref["target"], axis=1)
        assert row["max_hold_error_m"] == pytest.approx(error.max(), abs=1e-11)
        assert row["success"] == (error.max() <= 0.03)


def test_controlled_offsets_are_bounded_and_move_the_gripper():
    from experiments.panda import study_data

    m = panda.model()
    ref = study_data.reference()
    for t in study_data.EVAL.values():
        u = ref["u"][t : t + 4]
        np.testing.assert_array_equal(study_data.lateral(m, ref, t, u, [0, 0]), u)
        for xy in ([8, 0], [0, -8]):
            biased = study_data.lateral(m, ref, t, u, xy)
            np.testing.assert_array_equal(biased[:, -1], u[:, -1])
            assert np.max(np.abs(biased)) <= 1.0
            handoff = study_data.policy.make_handoff(m, ref, t, biased)
            shift = study_data.gripper_shift(m, ref, t + 4, handoff)
            assert shift[:2] @ np.asarray(xy) > 0
