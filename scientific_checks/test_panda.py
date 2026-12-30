"""Panda-specific software and recording checks. Use the optional Panda environment."""

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from experiments.panda import panda  # noqa: E402


def test_panda_window_alignment_and_clock():
    n = panda.STEPS + 1
    pose = np.arange(2 * n * 16).reshape(2, n, 16)
    ctrl = np.arange(2 * n * 8).reshape(2, n, 8)
    goal = np.array([[1, 2, 3], [4, 5, 6]])
    obs, chunks = panda.windows(dict(qpos=pose, ctrl=ctrl, target=goal))
    per_episode = n - panda.HORIZON
    assert len(obs) == len(chunks) == per_episode * 2
    for i in range(len(obs)):
        ep, t = divmod(i, per_episode)
        expected = panda.observe(t, pose[ep, t, 9:12], pose[ep, 0, 9:12], goal[ep])
        np.testing.assert_array_equal(obs[i], expected)
        np.testing.assert_array_equal(chunks[i], ctrl[ep, t + 1 : t + 1 + panda.HORIZON])


def test_panda_scores_use_deadline_and_bounds():
    x = np.zeros((3, 151, 16))
    x[:, :, 11] = 0.03
    x[:, 90, 11] = 0.3
    x[:2, -1, 11] = 0.3
    x[1, 10, 9] = 1.01
    scores = panda.scores(dict(qpos=x, target=np.tile([0, 0, 0.3], (3, 1))))
    assert scores == pytest.approx(dict(lifted=2 / 3, at_target=1 / 3, final_error_cm=9))


def test_panda_recorded_state_restores_at_approach_grasp_and_carry():
    m = panda.model()
    with np.load(panda.DATA / "panda.npz") as data:
        assert len(data["episode"]) == 64 and int(data["seed"]) == 11
        assert panda.scores(data)["at_target"] == 1
        assert m.opt.timestep * 4 == pytest.approx(0.02)
        fields = ("qpos", "qvel", "ctrl", "qacc_warmstart")
        arrays = {key: data[key] for key in fields}
        expected = np.clip(arrays["ctrl"][:, :-1] + 0.04 * data["action"], *m.actuator_ctrlrange.T)
        np.testing.assert_allclose(arrays["ctrl"][:, 1:], expected, atol=1e-14, rtol=0)
        targets, actions = data["target"], data["action"]
    for ep in range(len(targets)):
        for t in (0, 36, 67, 72, 81, 102, 149):
            d = panda.restore(m, dict(arrays, target=targets), ep, t)
            for key in fields:
                np.testing.assert_array_equal(getattr(d, key), arrays[key][ep, t])
            # Replay the stored normalized action independently of the absolute-target wrapper.
            d.ctrl[:] = np.clip(d.ctrl + 0.04 * actions[ep, t], *m.actuator_ctrlrange.T)
            for _ in range(4):
                mj.mj_step(m, d)
            mj.mj_forward(m, d)
            for key in fields:
                np.testing.assert_allclose(
                    getattr(d, key), arrays[key][ep, t + 1], atol=1e-10, rtol=0
                )


def test_panda_cli_checkpoint_round_trip_on_invented_rows(tmp_path, monkeypatch):
    from experiments.panda import __main__ as cli
    from experiments.panda.flow import FlowPolicy
    from rechunk.artifacts import receipt
    from rechunk.io import read_json

    data = tmp_path / "fake.npz"
    pose = np.zeros((1, 151, 16))
    ctrl = np.zeros((1, 151, 8))
    target = np.zeros((1, 3))
    np.savez(data, qpos=pose, ctrl=ctrl, target=target, workspace="demo", seed=1)
    captured = []

    def fake_fit(self, examples, steps, lr, seed):
        with torch.no_grad():
            self.field[-1].bias.fill_(0.25)
        return [0.125] * steps

    def fake_eval(policy, count, seed, workspace):
        captured.append(policy.field[-1].bias.detach().tolist())
        return dict(qpos=pose, ctrl=ctrl, target=target)

    monkeypatch.setattr(FlowPolicy, "fit", fake_fit)
    monkeypatch.setattr(panda, "evaluate", fake_eval)
    train, evaluate = tmp_path / "fit", tmp_path / "eval"
    common = ["--data", str(data), "--episodes", "1"]
    cli.main(["train", "--steps", "2", "--out", str(train), *common])
    cli.main(
        ["evaluate", "--out", str(evaluate), "--checkpoint", str(train / "policy.pt"), *common]
    )
    assert captured == [[0.25] * 64] * 2
    for folder in (train, evaluate):
        receipt(folder, read_json(folder / "run.json")["id"])
        assert read_json(folder / "tracking.json")["mode"] == "disabled"
    with pytest.raises(ValueError, match="different from the collection seed"):
        cli.main(["train", "--out", str(tmp_path / "invalid"), "--eval-seed", "1", *common])
