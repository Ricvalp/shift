"""Researcher only. CPU float64 torch. Numerical AD, affine and nonlinear checks."""

import numpy as np
import pytest
import torch

from rechunk.geometry import Options, solve
from rechunk.geometry.continuation import velocity
from rechunk.geometry.derivatives import Derivatives
from rechunk.geometry.system import System


def _step(h, u, nonlinear=True):
    new = 0.25 * h[:1] + 0.8 * h[1:2] + 0.1 * h[2:] + 0.6 * u
    if nonlinear:
        new = new + 0.2 * torch.sin(u + h[:1])
    return torch.cat((h[1:2], new, u))


@pytest.fixture
def query():
    return (
        np.array([-0.2, 0.5, 0.15]),
        np.array([[-0.1], [0.2]]),
        np.array([[0.4], [0.1]]),
        np.array([[-0.1], [0.2], [0.4], [-0.3]]),
    )


def test_prefix_jvp_mixed_block_and_endpoint(query):
    h, pe, p, ue = query
    w = np.tile([0.5, 0.2, 0.4, 0.25], (4, 1))
    ad = Derivatives(_step, h, pe, p, w, "cpu", 2, {})
    sys = System(ad, ue, np.arange(3), None, Options(), "lift", [])
    s = 0.35
    v, x, z, _ = velocity(sys, s, ue)
    ds = 1e-5

    def fd(a, b):
        return [(aa - bb) / (2 * ds) for aa, bb in zip(a, b)]

    mixed_dir = fd(ad.values(ad.prefix(s + ds), ue), ad.values(ad.prefix(s - ds), ue))
    np.testing.assert_allclose(z.dh_psi, mixed_dir[0], atol=1e-9)
    np.testing.assert_allclose(z.dh_end, mixed_dir[1], atol=1e-9)
    assert np.linalg.norm((x - ((1 - s) * ad.prefix(0) + s * ad.prefix(1))).numpy()) > 1e-6
    cols = [
        fd(ad.values(x, ue + ds * e[:, None]), ad.values(x, ue - ds * e[:, None]))
        for e in np.eye(ue.size)
    ]
    psi_u, d = (np.column_stack(group) for group in zip(*cols))
    np.testing.assert_allclose(z.D, d, atol=1e-9)
    np.testing.assert_allclose(z.J, psi_u, atol=1e-9)
    mixed = psi_u.T @ mixed_dir[0]
    assert np.linalg.norm(mixed) > 1e-4
    np.testing.assert_allclose(z.mixed, mixed, atol=1e-9)
    kkt = np.block([[psi_u.T @ psi_u, d.T], [d, np.zeros((3, 3))]])
    ref = np.linalg.solve(kkt, -np.r_[mixed, mixed_dir[1]])
    np.testing.assert_allclose(v.ravel(), ref[: ue.size], atol=1e-8)
    np.testing.assert_allclose(z.D @ v.ravel() + z.dh_end, 0, atol=1e-12)


def test_affine_transport_is_constrained_projection(query):
    def linear(h, u):
        return _step(h, u, nonlinear=False)

    opts = Options(endpoint_tol=1e-9, direct_ftol=1e-13)
    direct, lift = [solve(linear, *query, m, options=opts) for m in ("direct", "lift")]
    assert direct.ok, direct.diagnostics
    assert lift.ok, lift.diagnostics
    assert direct.diagnostics["stationarity_scaled"] <= opts.stationarity_tol
    assert lift.diagnostics["rank"] == 3 and lift.diagnostics["nullity"] == 1
    np.testing.assert_allclose(direct.u, lift.u, atol=1e-6, rtol=0)


@pytest.mark.parametrize("method", ("lift", "direct", "fixed"))
def test_frozen_anchor_noop(query, method):
    h, pe, _, ue = query
    result = solve(_step, h, pe, pe, ue, method)
    assert result.ok, result.diagnostics
    np.testing.assert_allclose(result.u, ue, atol=1e-12, rtol=0)
    assert result.diagnostics["endpoint_error"] < 1e-12


@pytest.mark.parametrize("method", ("lift", "direct", "fixed"))
def test_feasible_anchor_does_not_override_rank_audit(method):
    # At B=2 the endpoint is (gain * last_prefix_action, gain * u0, u1).
    # The full factor drops the weak u0 direction relative to u1. After
    # structural elimination it is the only nonzero singular value.
    gain = Options().rank_rtol / 10

    def step(h, u):
        return torch.cat((h[1:2], gain * h[-1:], u))

    prefix = np.array([[0.5]])
    block = np.array([[0.25], [-0.5]])
    result = solve(step, np.zeros(3), prefix, prefix, block, method)
    assert not result.ok and result.reason == "unstable_rank" and result.u is None
    np.testing.assert_array_equal(result.diagnostics["target"], [gain * 0.5, gain * 0.25, -0.5])
    failure = result.diagnostics["failure"]
    assert failure["full"]["rank"] == failure["reduced"]["rank"] == 1


def test_reject_incompatible_source():
    def step(h, u):
        return torch.cat((h[1:2], h[1:2] * (1 + u), u))

    # The expert prefix sets the state to zero. At that anchor the endpoint
    # state is insensitive to the correction, but sensitive to the prefix.
    result = solve(step, np.ones(3), [[-1.0]], [[-0.9]], np.zeros((4, 1)))
    assert not result.ok and result.reason == "incompatible"
    assert result.u is None


def test_nonlinear_grid_and_step_convergence(query):
    coarse = Options(endpoint_tol=1e-7)
    grid = (0.0, 0.3, 1.0)
    a, b = [solve(_step, *query, options=opt, grid=grid) for opt in (coarse, coarse.strict())]
    for result, tol in ((a, coarse.endpoint_tol), (b, coarse.strict().endpoint_tol)):
        assert result.ok, result.diagnostics
        assert tuple(s["s"] for s in result.samples) == grid
        for sample in result.samples:
            np.testing.assert_array_equal(sample["u"][-1], query[-1][-1])
            assert sample["endpoint_error"] <= tol
        assert all(
            rec["embedded_error"] <= 1 for rec in result.diagnostics["trace"] if rec["accepted"]
        )
    np.testing.assert_allclose(a.u, b.u, atol=1e-6, rtol=0)
