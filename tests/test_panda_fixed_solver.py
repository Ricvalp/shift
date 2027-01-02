"""Fixed-gripper solver regressions on invented dynamics, without a simulator."""

import numpy as np
import pytest

from experiments.panda.fixed_dynamics import ScheduledArm
from experiments.panda.study_teacher import defaults, solve, solve_fixed
from rechunk.geometry.options import Options
from rechunk.io import encode
from rechunk.recovery.shooting import shoot
from rechunk.recovery.transport import BoundedSystem


class Coupled:
    """Finger-dependent arm response with the last state sensitive to the finger."""

    scale = np.linspace(0.5, 2.0, 53)
    limit = 1.0

    def step(self, x, u):
        new = x.copy()
        new[:7] = (1 + 0.125 * u[7]) * x[:7] + (1 + 0.25 * u[7]) * u[:7]
        new[7] += u[7]
        new[-1] += 3 * u[7]
        return new

    def path(self, x, u):
        path = [x]
        for cmd in u:
            path.append(self.step(path[-1], cmd))
        return np.stack(path)

    def jac(self, states, u):
        A = np.tile(np.eye(53), (len(u), 1, 1))
        B = np.tile(np.eye(53, 8), (len(u), 1, 1))
        A[:, :7, :7] *= 1 + 0.125 * u[:, 7, None, None]
        B[:, :7, :7] *= 1 + 0.25 * u[:, 7, None, None]
        B[:, :7, 7] = 0.125 * states[:, :7] + 0.25 * u[:, :7]
        B[:, -1, 7] = 3
        return A, B


def example(k=4, b=8):
    prefix, block = np.zeros((k, 8)), np.zeros((b, 8))
    prefix[:, 7] = np.linspace(0.4, -0.1, k)
    block[:, 7] = np.linspace(-0.8, 0.2, b)
    query = prefix.copy()
    query[:, 0] = 0.025
    return np.zeros(53), prefix, query, block


@pytest.mark.parametrize("method", ["lift", "constrained", "direct", "shooting"])
@pytest.mark.parametrize("k,b", [(4, 8), (3, 3)])
def test_fixed_solver_expands_with_correct_timed_schedule(method, k, b):
    # Equal K and B catches accidental dispatch by command count.
    x, p, q, expert = example(k, b)
    model = Coupled()
    result = solve_fixed(model, x, p, q, expert, method, 123, defaults())
    assert result.ok, result.diagnostics
    assert result.u.shape == (b, 8)
    np.testing.assert_array_equal(result.u[:, 7], expert[:, 7])
    assert np.abs(result.u).max() <= 1
    target = model.path(x, np.vstack((p, expert)))[-1]
    end = model.path(x, np.vstack((q, result.u)))[-1]
    error = np.max(np.abs((end - target) / model.scale))
    d = result.diagnostics
    assert d["fixed_gripper"] and d["free_channels"] == 7
    assert d["endpoint_error"] == pytest.approx(error, abs=1e-14)
    assert error <= defaults()["solver"]["endpoint_tol"]
    if method != "shooting":
        assert d["rank"] == 7 and d["nullity"] == 7 * b - 7
    assert d["first_rejected_step"] is None
    encode(d)


def test_seven_channel_jacobian_matches_full_endpoint_and_mixed_rollout():
    x, p, q, expert = example(3, 3)
    model = Coupled()
    anchor, query = (model.path(x, u)[-1] for u in (p, q))
    full = BoundedSystem(model, anchor, query, expert, None, "lift", Options(), (x, p, q))
    block = ScheduledArm(model, expert[:, 7])
    restricted = BoundedSystem(
        block,
        anchor,
        query,
        expert[:, :7],
        None,
        "lift",
        Options(),
        (x, p[:, :7], q[:, :7]),
        prefix_dyn=ScheduledArm(model, p[:, 7]),
    )
    s = 0.325
    h, dh = restricted.prefix(s, tangent=True)
    hf, dhf = full.prefix(s, tangent=True)
    np.testing.assert_array_equal(h[1], hf[1])
    np.testing.assert_allclose(dh, dhf, atol=1e-14)
    v = np.linspace(-0.2, 0.2, 21).reshape(3, 7)
    z = restricted.linearize(h, v, dh)
    original = full.linearize(hf, block.expand(v), dhf)
    cols = np.flatnonzero(np.arange(24) % 8 != 7)
    np.testing.assert_allclose(z.D, original.D[:, cols], atol=1e-13)
    np.testing.assert_allclose(z.M, original.M[np.ix_(cols, cols)], atol=1e-13)
    np.testing.assert_allclose(z.mixed, original.mixed[cols], atol=1e-13)
    np.testing.assert_allclose(z.dh_end, original.dh_end, atol=1e-13)
    dv = np.sin(np.arange(v.size)).reshape(v.shape)
    eps = 1.0e-5
    plus = restricted.values(restricted.prefix(s + eps), v + eps * dv)
    minus = restricted.values(restricted.prefix(s - eps), v - eps * dv)
    np.testing.assert_allclose(
        (plus[0] - minus[0]) / (2 * eps), z.J @ dv.ravel() + z.dh_psi, atol=1e-10
    )
    np.testing.assert_allclose(
        (plus[1] - minus[1]) / (2 * eps), z.D @ dv.ravel() + z.dh_end, atol=1e-10
    )


def test_fixed_reuse_cannot_cross_between_free_and_fixed_or_perturb_the_schedule():
    x, p, q, u = example()
    model = Coupled()
    lift = solve_fixed(model, x, p, q, u, "lift", 1, defaults())
    reuse = solve_fixed(model, x, p, q, u, "constrained", 1, defaults(), ordinary=lift)
    assert reuse.ok and reuse.diagnostics["reused_lift"]
    np.testing.assert_array_equal(reuse.u, lift.u)
    with pytest.raises(ValueError, match="ordinary"):
        solve(model, x, p, q, u, "constrained", 1, defaults(), ordinary=lift)
    changed = u.copy()
    changed[-1, 7] += 1e-10
    with pytest.raises(ValueError, match="ordinary"):
        solve_fixed(model, x, p, q, changed, "constrained", 1, defaults(), ordinary=lift)
    q[-1, 7] += 1e-12
    with pytest.raises(ValueError, match="finger"):
        solve_fixed(model, x, p, q, u, "lift", 1, defaults())


def test_fixed_constraints_apply_to_arm_and_keep_the_same_finger_schedule():
    x, p, q, u = example(2, 3)
    p[:, 7] = q[:, 7] = 0
    u[:, 7] = 0
    u[0, 0] = -1
    model = Coupled()
    ordinary = solve_fixed(model, x, p, q, u, "lift", 1, defaults())
    assert ordinary.reason == "bounds"
    assert ordinary.diagnostics["first_rejected_step"]["reason"] == "bounds"
    bounded = solve_fixed(model, x, p, q, u, "constrained", 1, defaults(), ordinary=ordinary)
    assert bounded.ok and bounded.diagnostics["bounded_attempted"], bounded.diagnostics
    assert bounded.u[0, 0] == -1
    np.testing.assert_array_equal(bounded.u[:, 7], u[:, 7])
    np.testing.assert_allclose(bounded.u.sum(axis=0), u.sum(axis=0) - q.sum(axis=0), atol=1.0e-10)


def test_fixed_shooting_restarts_from_the_same_arm_draws_and_finger_times():
    class Stalled(Coupled):
        def __init__(self):
            self.commands = []

        def step(self, x, u):
            self.commands.append(u.copy())
            return x

        def jac(self, states, u):
            return np.tile(np.eye(53), (len(u), 1, 1)), np.zeros((len(u), 53, 8))

    model = Stalled()
    x, _, _, expert = example()
    expert[:, 0] = 0.123
    target = x.copy()
    target[-1] = 1.0
    arm = ScheduledArm(model, expert[:, 7])
    result = shoot(
        arm,
        x,
        target,
        expert[:, :7],
        key=6,
        restarts=4,
        lm_steps=2,
        endpoint_tol=1.0e-4,
        action_dim=7,
        restart_width=8,
        step_at=arm.step_at,
    )
    assert not result.ok and result.diagnostics["restarts_attempted"] == 4
    expected = np.random.default_rng(6).uniform(-1, 1, (2, len(expert), 8))
    calls = np.asarray(model.commands).reshape(4, len(expert), 8)
    np.testing.assert_array_equal(calls[0], expert)
    np.testing.assert_array_equal(calls[1, :, :7], 0.0)
    np.testing.assert_array_equal(calls[2:, :, :7], expected[:, :, :7])
    np.testing.assert_array_equal(calls[:, :, 7], np.tile(expert[:, 7], (4, 1)))


def test_no_hidden_warmstart_drop(monkeypatch):
    class Memory(Coupled):
        def step(self, x, u):
            state = super().step(x, u)
            state[-1] += 100 * u[1]
            return state

    from experiments.panda import study_teacher

    x, p, q, u = example()
    p[:, 7] = q[:, 7] = 0
    u[:, 7] = 0
    bad = u[:, :7].copy()
    bad[0, 0] = -q[:, 0].sum()
    bad[1, 1] = 1e-5
    monkeypatch.setattr(study_teacher, "_candidate", lambda *a: bad)
    result = solve_fixed(Memory(), x, p, q, u, "direct", 1, defaults())
    assert not result.ok and result.reason == "endpoint" and result.u is None
    assert result.diagnostics["endpoint_error"] == pytest.approx(5e-4)
