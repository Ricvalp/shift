"""Small integration and numerical checks. Never scheduled by default pytest."""

import numpy as np
import pytest

from rechunk.__main__ import parser
from rechunk.geometry.options import Options
from rechunk.io import read_json, write_json
from rechunk.recovery import pendulum, pushing, swing
from rechunk.recovery.transport import MarkovSystem, correct, dynamics


@pytest.mark.parametrize("plant", [pendulum, pushing])
def test_rollout_mixed_derivative(plant):
    dyn = dynamics(plant)
    if plant is pendulum:
        x, u = np.array([0.5, 0.4]), np.ones((7, 1)) * 0.2
    else:
        x, u = pushing._reference()
        x = dyn.path(x, u[:23])[-1]
        u = u[23:31]
    q = x + 0.001 * dyn.scale
    y = dyn.path(x, u)[-1] + 0.0003 * dyn.scale
    sys = MarkovSystem(dyn, x, q, u, y, "lift", Options())
    v = sys.expert
    h, dh = sys.prefix(0.2, True)
    lin = sys.linearize(h, v, dh)
    p = np.random.default_rng(42).standard_normal(v.shape) * 0.1
    eps = 1e-6
    xp, ep = sys.values(sys.prefix(0.2 + eps), v + eps * p)
    xm, em = sys.values(sys.prefix(0.2 - eps), v - eps * p)
    np.testing.assert_allclose((xp - xm) / (2 * eps), lin.J @ p.ravel() + lin.dh_psi, atol=2e-8)
    np.testing.assert_allclose((ep - em) / (2 * eps), lin.D @ p.ravel() + lin.dh_end, atol=2e-8)


@pytest.mark.parametrize("method", ["lift", "fixed", "direct"])
def test_markov_corrector_keeps_full_state_but_last_command_is_free(method):
    dyn = dynamics(pendulum)
    x = np.array([0.35, -0.3])
    q = x + [0.0003, 0.0001]
    u = np.zeros((8, 1))
    goal = dyn.path(x, u)[-1] + [0.00005, 0.0]
    result = correct(
        dyn, x, q, u, method, target=goal, options=Options(max_step=0.2, endpoint_tol=1e-8)
    )
    assert result.ok, result.diagnostics
    assert abs(result.u[-1, 0]) > 1e-5
    assert dyn.distance(dyn.path(q, result.u)[-1], goal) < 2e-8


def test_one_step_incompatible_and_bounds():
    dyn = dynamics(pendulum)
    x = np.zeros(2)
    assert not correct(dyn, x, x + [0.01, 0], np.zeros((1, 1)), "lift").ok
    assert correct(dyn, x, x, np.ones((3, 1)) * 4, "lift").reason == "bounds"


def test_replay_does_not_change_acceptance():
    model = dynamics(pendulum)
    from dataclasses import replace

    exact = replace(model, step=lambda x, u: model.step(x, u) + [0.1, 0])
    x = np.array([0.2, 0.1])
    u = np.zeros((5, 1))
    row = swing._attempt(model, exact, x, model.path(x, u), u, u, {}, 0.01, 15.0, 4)
    assert row["model_valid"] and not row["valid"]


def test_shooting_restart_order_and_bc_control():
    model = dynamics(pendulum)
    x = np.array([0.4, 0.5])
    u = np.full((8, 1), 0.2)
    y = model.path(x, u)[-1]
    cfg = dict(restarts=3, lm_steps=10)
    vs, _ = swing.shooting(model, x, u, y, cfg, 0)
    assert np.abs(vs).max() <= 3.0
    np.testing.assert_allclose(model.path(x, vs)[:, -1], np.broadcast_to(y, (3, 2)), atol=1e-7)
    bc = lambda x: np.full((len(x), 1), 0.2)
    scores, _ = swing.branches(model, bc, x, [u[:0], u], 16)
    assert scores[0] == scores[1]


def fixture_run(tmp_path, task, updates, names):
    conf = tmp_path / "cfg.json"
    write_json(conf, updates)
    root = tmp_path / task
    cmd = [
        "recovery",
        task,
        "--out",
        str(root),
        "--config",
        str(conf),
        "--wandb",
        "disabled",
        "--only",
        *names,
    ]
    if task == "pendulum":
        cmd += ["--workers", "2"]
    args = parser().parse_args(cmd)
    args.func(args)
    for name in ["base", *names]:
        assert (root / name / "DONE.json").exists()
        assert list((root / name / "motion").glob("*.gif"))
    assert (root / "summary.csv").exists()
    assert (root / "motion.html").is_file()
    resume = parser().parse_args(cmd + ["--resume"])
    resume.func(resume)
    return root


def test_pendulum_wiring(tmp_path):
    root = fixture_run(
        tmp_path,
        "pendulum",
        dict(
            wm_updates=1,
            wm_width=12,
            bc_width=12,
            bc_epochs=1,
            batch=8,
            frames=28,
            horizons=[1, 4],
            lm_steps=2,
            restarts=2,
            radii=[0.5, 1.0],
            validation_windows=2,
            solver=dict(max_steps=4, max_retries=2),
        ),
        ["exact", "ccil-n8-expert"],
    )
    assert read_json(root / "ccil-n8-expert" / "bank.json") == read_json(
        root / "exact" / "bank.json"
    )


def test_pushing_wiring(tmp_path):
    from rechunk.recovery.playback import _Clip

    root = fixture_run(
        tmp_path,
        "pushing",
        dict(
            wm_steps=1,
            wm_episodes=3,
            val_episodes=1,
            wm_horizon=3,
            wm_batch=4,
            wm_width=12,
            train_times=[4],
            draws=1,
            repeats=1,
            offsets=[0, 0.03],
            phases={"approach": 6},
            policy_width=16,
            base_steps=1,
            policy_blocks=1,
            post_steps=1,
            policy_batch=4,
            heun=1,
            validation_windows=2,
            solver=dict(max_steps=4, max_retries=2),
        ),
        ["exact", "multistep"],
    )
    for f in ("proposals.json", "handoffs.json"):
        assert read_json(root / "exact" / f) == read_json(root / "multistep" / f)
    assert (root / "exact" / "recovery.pdf").is_file()
    clip = _Clip.load(next((root / "exact" / "motion").glob("lift-*.npz")))
    assert clip.phases[4] == "Prefix end"
    assert "replan point" in clip.phases[8]
    assert clip.phases[12].endswith("end")
    assert clip.phases[13:] == ("Expert suffix",) * 8
    assert "Prefix end" in (root / "motion.html").read_text()


def test_pusher_only_improvement_and_wrapped_object_rotation():
    from rechunk.recovery.students import _pose_error, physical

    pose = np.zeros(8)
    pose[2:5] = [0.003, -0.004, 2 * np.pi - 0.1]
    np.testing.assert_allclose(_pose_error(pose, np.zeros(8)), [0.005, 0.1], atol=1e-14)
    # Far away from the T, exactly reverse a short pusher displacement.
    model = dynamics(pushing)
    x = np.zeros(8)
    x[0] = -1
    u = np.zeros((3, 2))
    data = {"x": model.path(x, u)[None], "u": u[None]}
    prefix = np.array([[0.1, 0.0]])
    label = dict(
        time=0,
        id=0,
        accepted=True,
        method="lift",
        condition="natural",
        reason="ok",
        actions=np.array([[-0.1, 0.0], [0.0, 0.0]]),
        query=model.path(x, prefix)[-1],
        predicted_miss=0.05,
        predicted_handoff_benefit=0.05,
        predicted_end_error=0.0,
    )
    row = physical(dict(K=1, B=2), data, model, {"prefix": prefix}, label)
    assert row["end_benefit"] == pytest.approx(0.05)
    for stage in ("handoff", "end"):
        assert row[f"accepted_{stage}_translation_benefit_m"] == 0
        assert row[f"accepted_{stage}_rotation_benefit_rad"] == 0
        assert row[f"{stage}_translation_prediction_error_m"] == 0
    row = physical(dict(K=1, B=2), data, model, {"prefix": prefix}, dict(label, accepted=False))
    assert row["end_benefit"] == row["end_translation_benefit_m"] == 0
    assert "accepted_end_translation_benefit_m" not in row


def test_prefix_tangent_on_contact_path():
    dyn = dynamics(pushing)
    x, u = pushing._reference()
    x = dyn.path(x, u[:24])[-1]
    p0 = u[24:28]
    p1 = p0 + np.array([0.005, -0.007])
    sy = MarkovSystem(
        dyn,
        dyn.path(x, p0)[-1],
        dyn.path(x, p1)[-1],
        u[28:36],
        None,
        "lift",
        Options(),
        (x, p0, p1),
    )
    h, dh = sy.prefix(0.4, True)
    check = (sy.prefix(0.40001)[1] - sy.prefix(0.39999)[1]) / (2e-5)
    np.testing.assert_allclose(dh, check, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(h[1], dyn.path(x, p0 + 0.4 * (p1 - p0))[-1], atol=1e-12)


def test_refinement_outage_keeps_model_decision(monkeypatch):
    dyn = dynamics(pendulum)

    def broken(*args):
        raise FloatingPointError

    monkeypatch.setattr(pendulum, "refined", broken)
    x = np.array([0.3, 1.0])
    u = np.zeros((4, 1))
    row = swing._attempt(dyn, dyn, x, dyn.path(x, u), u, u, {}, 0.01, 15.0, 4)
    assert row["model_valid"] and row["valid"] is None and "actions" in row


def test_first_restart_cannot_cherry_pick_replay():
    info = dict(start=1, method="shooting", horizon=8, one_step="infeasible", radius=0.5)
    rows = [
        dict(info, first=True, valid=False, restart=0),
        dict(info, first=False, valid=True, restart=1),
        dict(info, first=False, horizon=16),
    ]
    chosen, missing = list(swing.first_attempts(rows))
    assert chosen["restart"] == 0 and not chosen["valid"]
    assert missing["operational_gain"] == 0 and not missing["model_valid"]


def test_intersection_matches_inputs_and_target_controls():
    from rechunk.recovery.students import cohorts

    data = {"x": np.arange(14 * 8).reshape(1, 14, 8), "u": np.arange(13 * 2).reshape(1, 13, 2)}

    def record(i, a):
        return dict(time=i, query=np.full(8, i), actions=np.full((4, 2), a))

    labels = {
        "fixed": {},
        "direct": {3: record(1, 2), 4: record(3, 3)},
        "lift": {4: record(3, 4), 5: record(5, 5)},
    }
    conditions = {name: (pairs, ids) for name, pairs, ids in cohorts(dict(H=4, K=2), data, labels)}
    for m in ("Paired direct", "Paired lift"):
        assert conditions[m][1] == [4]
        assert (conditions[m][0][0] == 3).all()
    assert conditions["Fixed"] == (None, [])
    assert np.array_equal(conditions["Copied"][0][0], conditions["ReCHUNK"][0][0])
    assert np.array_equal(conditions["Copied"][0][1], conditions["Duplication"][0][1])
    assert np.array_equal(conditions["Duplication"][0][0], data["x"][0, [5, 7]])
