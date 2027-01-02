"""Small analytic fixtures for the Panda solver contract, without MuJoCo or JAX."""

import json

import numpy as np
import pytest

from experiments.panda.study_teacher import defaults, solve
from rechunk.geometry.options import Options
from rechunk.io import encode
from rechunk.recovery.transport import BoundedSystem


class Integrator:
    """Eight integrators embedded in a state with redundant endpoint rows."""

    scale = np.linspace(0.5, 2.0, 53)
    limit = 1.0
    G = np.eye(53, 8)
    G[-1, -1] = 4.0

    def step(self, x, u):
        return x + self.G @ u

    def path(self, x, u):
        return np.vstack((x, x + np.cumsum(u @ self.G.T, axis=0)))

    def jac(self, states, u):
        return np.tile(np.eye(53), (len(u), 1, 1)), np.tile(self.G, (len(u), 1, 1))


def problem():
    x = np.zeros(53)
    p = np.zeros((2, 8))
    q = p.copy()
    q[:, [0, -1]] = [0.05, -0.02]
    return x, p, q, np.zeros((3, 8))


def test_prefix_and_rollout_sensitivities():
    dyn = Integrator()
    x, p, q, expert = problem()
    anchor, query = dyn.path(x, p)[-1], dyn.path(x, q)[-1]
    system = BoundedSystem(dyn, anchor, query, expert, None, "lift", Options(), source=(x, p, q))
    s = 0.3
    h, dh = system.prefix(s, tangent=True)
    v = np.linspace(-0.1, 0.1, expert.size).reshape(expert.shape)
    dv = np.cos(np.arange(v.size)).reshape(v.shape)
    z = system.linearize(h, v, dh)
    assert np.linalg.norm(z.mixed) > 0.01
    eps = 1e-5
    for ds, du, dpsi, dend in [
        (1, np.zeros_like(v), z.dh_psi, z.dh_end),
        (0, dv, z.J @ dv.ravel(), z.D @ dv.ravel()),
    ]:
        left = system.values(system.prefix(s - eps * ds), v - eps * du)
        right = system.values(system.prefix(s + eps * ds), v + eps * du)
        np.testing.assert_allclose((right[0] - left[0]) / (2 * eps), dpsi, atol=1e-10)
        np.testing.assert_allclose((right[1] - left[1]) / (2 * eps), dend, atol=1e-10)


@pytest.mark.parametrize("method", ["lift", "direct", "constrained", "shooting"])
def test_correct_shared_target_and_charge_work(method):
    dyn = Integrator()
    cfg = json.loads(json.dumps(defaults()))
    x, p, q, expert = problem()
    result = solve(dyn, x, p, q, expert, method, 71, cfg)
    assert result.ok, result.diagnostics
    assert result.u.shape == expert.shape
    assert np.abs(result.u).max() <= 1
    end = dyn.path(x, np.vstack((q, result.u)))[-1]
    target = dyn.path(x, np.vstack((p, expert)))[-1]
    error = np.max(np.abs((end - target) / dyn.scale))
    assert error <= cfg["solver"]["endpoint_tol"]
    d = json.loads(encode(result.diagnostics))
    assert d["eligible"] and d["endpoint_error"] == pytest.approx(error)
    assert d["model_calls"] >= d["derivative_calls"] > 0
    assert d["incremental_model_calls"] == d["model_calls"]
    assert d["incremental_seconds"] == d["seconds"] > 0
    if method == "shooting":
        assert d["selected_restart"] == 0
        np.testing.assert_allclose(result.u[:, 0], -0.1 / 3, atol=1e-5)
    else:
        # x0 = 0.1, state cost weight 1 / 0.5², fixed x3 = 0.
        # The two optimal interior states solve 6*x_i=x_{i-1}+x_{i+1}.
        assert d["rank"] == 8
        np.testing.assert_allclose(result.u[:, 0], np.array([-29, -5, -1]) / 350, atol=2e-6)


@pytest.mark.parametrize("method", ["lift", "direct", "constrained", "shooting"])
def test_no_drift_uses_full_scaled_infinity_norm_before_solver(method):
    x, p, q, expert = problem()
    q[:] = 0
    q[0, :7] = 4e-5
    res = solve(Integrator(), x, p, q, expert, method, 5, defaults())
    assert res.reason == "no_drift" and not res.ok and res.u is None
    d = res.diagnostics
    assert d["predicted_miss"] > 1e-4 > d["initial_error"]
    assert not d["eligible"] and d["derivative_calls"] == 0


def test_reuse_bound_to_input_and_solution_and_accounted_separately():
    dyn = Integrator()
    cfg = defaults()
    args = problem()
    base = solve(dyn, *args, "lift", 0, cfg)
    shared = solve(dyn, *args, "constrained", 0, cfg, ordinary=base)
    np.testing.assert_array_equal(shared.u, base.u)
    assert shared.ok and shared.diagnostics["reused_lift"]
    assert shared.diagnostics["incremental_model_calls"] == 0
    assert shared.diagnostics["model_calls"] == base.diagnostics["model_calls"]
    assert base.diagnostics["method"] == "lift"
    other = defaults()
    other["solver"]["endpoint_tol"] /= 10
    with pytest.raises(ValueError, match="ordinary"):
        solve(dyn, *args, "constrained", 0, other, ordinary=base)
    base.u[0, 0] += 0.05
    with pytest.raises(ValueError, match="ordinary"):
        solve(dyn, *args, "constrained", 0, cfg, ordinary=base)


def test_bounded_restart_preserves_all_endpoints_at_active_limit():
    dyn = Integrator()
    x, p, q, u = problem()
    q[:, -1] = 0
    u[0, 0] = -1
    base = solve(dyn, x, p, q, u, "lift", 0, defaults())
    assert base.reason == "bounds" and base.u is None
    c = solve(dyn, x, p, q, u, "constrained", 0, defaults(), ordinary=base)
    info = json.loads(encode(c.diagnostics))
    assert c.ok and info["bounded_attempted"], info
    assert [a["reason"] for a in info["attempts"]] == ["bounds", "ok"]
    assert np.max(np.abs(c.u)) <= 1 and c.u[0, 0] == -1
    np.testing.assert_allclose(c.u.sum(axis=0), u.sum(axis=0) - q.sum(axis=0), atol=1e-10)


def test_singular_failure_is_a_rejection_without_a_label():
    class Broken(Integrator):
        def jac(self, states, u):
            raise FloatingPointError("contact singularity")

    for method in ("lift", "direct", "constrained", "shooting"):
        result = solve(Broken(), *problem(), method, 0, defaults())
        assert not result.ok and result.u is None
        assert result.diagnostics["eligible"] and result.diagnostics["derivative_calls"] > 0
        encode(result.diagnostics)


def test_malformed_commands_rejected_before_backend():
    x, p, q, u = problem()
    with pytest.raises(ValueError, match="prefixes"):
        solve(Integrator(), x, p, q[:-1], u, "lift", 0, defaults())
    for bad in (np.nan, 1 + 1e-14):
        u[0, 0] = bad
        with pytest.raises(ValueError, match="normalized"):
            solve(Integrator(), x, p, q, u, "shooting", 0, defaults())


@pytest.mark.parametrize(
    ("face", "excess", "accepted"),
    [
        (1, np.spacing(1.0), True),
        (0, np.spacing(1.0), False),
        (-1, np.spacing(1.0), False),
        (1, 1e-12, False),
    ],
)
def test_shooting_roundoff_only_on_solver_identified_face(monkeypatch, face, excess, accepted):
    from types import SimpleNamespace

    from rechunk.geometry.linear import Failure
    from rechunk.recovery import shooting

    def bvls(*args, **kwargs):
        return SimpleNamespace(
            success=True,
            x=np.r_[1.0 + excess, np.zeros(7)],
            active_mask=np.r_[face, np.zeros(7)],
        )

    monkeypatch.setattr(shooting, "lsq_linear", bvls)
    args = (np.zeros((1, 8)), np.zeros(8), np.eye(8), 1e-3)
    with pytest.raises(Failure, match="bounds"):
        shooting._trial(*args)  # historical planar behavior
    log = dict(components=0, max_excess=0.0)
    if accepted:
        trial = shooting._trial(*args, roundoff_log=log)
        assert np.max(np.abs(trial)) == trial[0, 0] == 1
        assert log == dict(components=1, max_excess=excess)
    else:
        with pytest.raises(Failure, match="bounds"):
            shooting._trial(*args, roundoff_log=log)


@pytest.mark.parametrize("reason", ["endpoint", "no_improvement"])
def test_all_terminal_rows_and_l2_improvement_rechecked(monkeypatch, reason):
    from experiments.panda import study_teacher

    dyn = Integrator()
    x, p, q, expert = problem()
    q[:] = 0
    candidate = expert.copy()
    if reason == "endpoint":
        # The 53rd coordinate violates the tolerance while all others pass.
        q[0, -1] = 0.02
        candidate[0, -1] = -0.02 + 6e-5
    else:
        # Passing the infinity-norm test can still worsen the L2 miss.
        q[0, 0] = 6e-5
        candidate[0, :7] = 8e-5 * dyn.scale[:7] - q[0, :7]
    monkeypatch.setattr(study_teacher, "_candidate", lambda *args: candidate)
    result = solve(dyn, x, p, q, expert, "direct", 0, defaults())
    assert result.reason == reason and result.u is None and not result.ok


def test_homotopy_runs_intermediate_prefixes_and_charges_every_rollout():
    class Counted(Integrator):
        model_calls = 0

        def __init__(self):
            self.prefixes = []

        def path(self, x, u):
            self.model_calls += len(u)
            if len(u) == 2:
                self.prefixes.append(u)
            return super().path(x, u)

    dyn = Counted()
    x, p, q, expert = problem()
    result = solve(dyn, x, p, q, expert, "lift", 0, defaults())
    assert result.ok and result.diagnostics["model_calls"] == dyn.model_calls
    assert any(np.array_equal(prefix, q / 2) for prefix in dyn.prefixes)


def test_reference_failure_charges_the_attempted_block():
    class BadReference(Integrator):
        def path(self, x, u):
            if len(u) == 3:
                raise FloatingPointError("Outside chart")
            return super().path(x, u)

    result = solve(BadReference(), *problem(), "lift", 0, defaults())
    assert not result.ok and result.reason == "FloatingPointError"
    assert result.diagnostics["model_calls"] == 2 + 2 + 3
