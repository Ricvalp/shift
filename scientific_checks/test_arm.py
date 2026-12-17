"""Riccardo only. Explicit invocation runs scientific calculations on CPU.

Use '-k "not enumeration and not kkt"' for the inexpensive NumPy/SciPy
checks. The KKT agreement check additionally needs CPU PyTorch.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from rechunk.arm import coefficients as theory
from rechunk.arm import mechanics as plant
from rechunk.arm import numerics as num
from rechunk.arm.scalar import regression, scalar_cell
from rechunk.arm.study import METHODS, measure
from rechunk.io import read_json


@pytest.fixture
def cfg():
    return read_json(Path(__file__).parents[1] / "configs" / "arm.json")


@pytest.mark.parametrize("theta", (0.0, np.pi / 2))
def test_prefix_endpoint_and_metric(theta):
    zeros = np.zeros(2)
    np.testing.assert_array_equal(plant.query(theta, np.zeros(4)), np.zeros(6))
    np.testing.assert_array_equal(plant.embed(theta, np.zeros(6), zeros), np.zeros(8))
    x = np.array([0.008, -0.003, -0.012, 0.015])
    r = np.array([0.009, -0.012])

    def record(x, r):
        h = plant.query(theta, x)
        prefix = plant.prefix(theta, x)
        np.testing.assert_allclose(prefix[-1], 0.0)
        np.testing.assert_allclose(plant.rollout(theta, np.zeros(6), prefix)[-1], h)
        np.testing.assert_allclose(h[-2:], 0.0)
        u = plant.commands(theta, h, r)
        traj = plant.rollout(theta, h, u)
        np.testing.assert_allclose(traj[1, 2:4], r, atol=1e-14)
        np.testing.assert_allclose(traj[2, 2:4], 0.0, atol=1e-14)
        np.testing.assert_allclose(traj[-1], 0.0, atol=1e-14)
        assert plant.diagnostics(theta, h, r, 1e-11)["rank"] == 6
        return h, np.hstack((traj[:-1], u)), plant.embed(theta, h, r)

    h, full, z = record(x, r)
    other, full2, z2 = record(x[::-1], -r)
    dh = h - other
    np.testing.assert_allclose(
        np.sum((full - full2) ** 2),
        np.sum((z - z2) ** 2) + dh[:2] @ dh[:2] + 2 * (dh[2:4] @ dh[2:4]),
        rtol=2e-13,
    )
    # Check every analytic derivative away from the zero-residual case.
    jac, _ = plant.fiber_derivatives(theta, h, r)
    cs = plant.complex_jacobian(lambda s: plant.embed(theta, h, s), r)
    np.testing.assert_allclose(jac, cs, rtol=2e-13, atol=2e-14)
    hess = num.objective(theta, h, r, z2)[2]
    true = plant.complex_jacobian(lambda s: num.objective(theta, h, s, z2)[1], r)
    np.testing.assert_allclose(hess, true, rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize("theta", (0.0, np.pi / 2))
def test_anchor_derivatives_and_orientation(theta):
    tensors = theory.anchor(theta)
    g, linear, sym, omega = [tensors[k] for k in ("G_0", "L_0", "S", "Omega")]
    qprime = plant.complex_jacobian(lambda x: plant.query(theta, x), np.zeros(4))
    np.testing.assert_allclose(qprime[:2], np.hstack((np.eye(2), -np.eye(2))), atol=1e-13)
    np.testing.assert_allclose(qprime[2:4], np.eye(4)[:2], atol=1e-13)
    k = plant.complex_jacobian(
        lambda x: plant.embed(theta, plant.query(theta, x), np.zeros(2)), np.zeros(4)
    )
    np.testing.assert_allclose(k, tensors["K_x"], atol=1e-13)
    jac = plant.fiber_derivatives(theta, np.zeros(6), np.zeros(2), second=False)
    np.testing.assert_allclose(g, jac.T @ jac, atol=1e-13)
    np.testing.assert_allclose(
        linear, np.column_stack([plant.linear_r(theta, h) for h in qprime.T]), atol=1e-13
    )
    for i, ei in enumerate(np.eye(4)):

        def jac_at(t):
            return plant.fiber_derivatives(
                theta, plant.query(theta, t * ei), t * linear[:, i], second=False
            )

        np.testing.assert_allclose(jac_at(1j * 1e-25).imag / 1e-25, tensors["D"][i], atol=1e-12)

    def derivative(i, j):
        # The oriented bracket d_i L_j - d_j L_i fixes the sign independently.
        def leg(t):
            return plant.horizontal(theta, t * np.eye(4)[i], t * linear[:, i], np.eye(4)[j])

        return (leg(1e-5) - leg(-1e-5)) / 2e-5

    for i, j in product(range(4), repeat=2):
        np.testing.assert_allclose(derivative(i, j) - derivative(j, i), omega[i, j], atol=3e-8)
    np.testing.assert_array_equal(sym, sym.swapaxes(0, 1))
    np.testing.assert_array_equal(omega, -omega.swapaxes(0, 1))
    if theta == 0.0:
        np.testing.assert_array_equal(sym, 0.0)
        np.testing.assert_array_equal(omega, 0.0)
        for beta in (0, 1):
            assert all(value == 0.0 for value in theory.predict(tensors, beta).values())
    else:
        np.testing.assert_allclose(g, [[122, 48], [48, 26]], atol=1e-13)
        for beta, expected in enumerate(
            ((15.305611, 12.534982, 12.534982), (24.513026, 13.826549, 12.534982))
        ):
            pred = theory.predict(tensors, beta)
            np.testing.assert_allclose(
                [pred["curvature"], pred["vertical"]],
                [0.7393484619, 11.7956334592],
                rtol=0.0,
                atol=1.2e-10,
            )
            np.testing.assert_allclose([pred[k] for k in METHODS], expected, rtol=0.0, atol=1.2e-6)


@pytest.mark.parametrize("theta", (0.0, np.pi / 2))
def test_first_order_and_reflection(theta, cfg):
    direction = np.array([2.0, 0.0, -1.0, 1.0])
    mean = np.array([1.0, 1.0, 0.0, 0.0])

    def corrected(eps):
        h = plant.query(theta, eps * direction)
        approx = plant.linear_r(theta, h)
        straight = num.lift(theta, eps * direction, np.zeros(4), cfg["solver"], [])
        waypoint = num.lift(theta, eps * direction, eps * mean, cfg["solver"], [])
        direct, _, _ = num.project(theta, h, np.zeros(8), approx, cfg["solver"], cfg, {})
        return np.stack((direct, straight, waypoint, approx))

    eps = 1e-5
    positive, negative = corrected(eps), corrected(-eps)
    actual = (positive - negative) / (2 * eps)
    for row in actual:
        np.testing.assert_allclose(row, theory.anchor(theta)["L_0"] @ direction, atol=1e-7)
    if theta == 0.0:
        np.testing.assert_allclose(positive, -negative, atol=1e-16)


@pytest.mark.parametrize("elbow,method", (("bent", "direct"), ("extended", "straight")))
def test_enumeration_and_resolution(elbow, method, cfg):
    cell = measure(cfg, elbow, 1, 1e-4, method)
    summary = cell["summary"]
    assert summary["status"] == "resolved", summary
    assert summary["min_endpoint_rank"] == 6 and summary["min_hessian_eigenvalue"] > 0
    assert summary["diagonal_max"] == 0.0
    assert summary["symmetrized"] == pytest.approx(summary["eerd"], rel=2e-15, abs=0.0)
    assert summary["higher_quadrature"] == pytest.approx(summary["eerd"], rel=1e-11, abs=0.0)
    assert summary["uncertainty_ratio"] < cfg["cell_linear_rtol"]
    pairs = cell["pairs"]
    assert [(p["source"], p["target"]) for p in pairs] == list(product(range(16), repeat=2))
    changes = []
    for p in pairs:
        src, dst = (cell["queries"][p[k]] for k in ("source", "target"))
        grad = num.objective(summary["theta"], dst["h"], p["optimum"], src["z"])[1]
        np.testing.assert_allclose(grad, p["solver"]["gradient"], atol=1e-20)
        changes.append(np.linalg.norm(p["delta"]))
    assert max(changes) > 0.0
    if elbow == "bent":
        assert summary["quartic"] == pytest.approx(24.508568, abs=1.2e-6, rel=0.0)
    else:
        assert summary["sixth"] > 0.0
        tighter = measure(cfg, elbow, 1, 1e-4, method, tighter=True)["summary"]
        assert tighter["status"] == "resolved"
        assert summary["sixth"] == pytest.approx(tighter["sixth"], rel=cfg["refine_rtol"], abs=0.0)
        larger = measure(cfg, elbow, 1, 1e-3, method)["summary"]
        assert larger["status"] == "resolved"
        assert summary["sixth"] == pytest.approx(larger["sixth"], rel=0.02, abs=0.0)


@pytest.mark.parametrize(
    "elbow,beta,eps,method",
    [
        ("extended", 0, 1.5e-4, "direct"),
        ("extended", 0, 2.2e-4, "direct"),
        ("extended", 1, 1.5e-4, "direct"),
        ("bent", 0, 0.015, "straight"),
        ("bent", 1, 0.022, "mean"),
        ("extended", 1, 0.04, "direct"),
    ],
)
def test_enumeration_newton_backtracking(cfg, elbow, beta, eps, method):
    """Regression cases for failed assignments and fresh pair projections."""
    cell = measure(cfg, elbow, beta, eps, method)
    summary = cell["summary"]
    assert summary["status"] == "resolved", summary
    assert summary["failed_queries"] == 0 and summary["pairs"] == 256
    assert summary["min_endpoint_rank"] == 6 and summary["min_hessian_eigenvalue"] > 0
    assert summary["max_endpoint"] <= cfg["endpoint_atol"]
    assert summary["uncertainty_ratio"] <= cfg["cell_linear_rtol"]
    assert summary["diagonal_max"] == 0.0
    assert summary["symmetrized"] == pytest.approx(summary["eerd"], rel=2e-15, abs=0)


@pytest.mark.parametrize("beta", (0, 1))
@pytest.mark.parametrize("method", METHODS)
def test_scalar_regression(cfg, beta, method):
    def measure_at(k, eps):
        row, _, pairs = scalar_cell(cfg, k, beta, eps, method)
        assert [(p["source"], p["target"]) for p in pairs] == list(product(range(4), repeat=2))
        assert row["prefix_error"] < 1e-14 and row["max_endpoint"] < 1e-14
        return row

    fine, coarse = 1e-4, 1e-3
    linear = measure_at(0.0, fine)
    assert linear["eerd"] < 1e-34
    assert regression(linear)["regression_check"]

    small = measure_at(1.0, fine)
    large = measure_at(1.0, coarse)
    check = regression(small)
    assert check["regression_check"], check
    # Independently cancel the O(eps) term without using its analytic coefficient.
    # The remaining extrapolation error is O(fine * coarse).
    limit = (coarse * small["quartic"] - fine * large["quartic"]) / (coarse - fine)
    expected = ((16, 12, 12), (32, 16, 12))[beta][METHODS.index(method)] / 27
    assert check["prediction"] == expected
    assert limit == pytest.approx(expected, rel=0, abs=1e-5)


def test_reduced_and_general_kkt(cfg):
    import torch

    from rechunk.geometry import Options, solve

    theta = np.pi / 2

    def torch_step(h, u):
        a, b = h[:2], h[2:4]
        x, y = b - a
        angle = theta + b[1]
        c = torch.cos(angle)
        m = torch.stack((3 + 2 * c, 1 + c, 1 + c, torch.ones_like(c))).reshape(2, 2)
        coriolis = torch.sin(angle) * torch.stack((-2 * x * y - y * y, x * x))
        return torch.cat((b, 2 * b - a + torch.linalg.solve(m, u - coriolis), u))

    x = np.array([0.003, 0.001, -0.003, 0.003])
    r = num.lift(theta, x, np.zeros(4), cfg["tighter"], [])
    expected = plant.commands(theta, plant.query(theta, x), r)
    opts = Options(
        endpoint_tol=1e-12,
        rtol=1e-10,
        atol=1e-13,
        max_step=0.03,
        rank_rtol=1e-9,
        compatibility_tol=1e-10,
    )
    result = solve(
        torch_step,
        np.zeros(6),
        np.zeros((3, 2)),
        plant.prefix(theta, x),
        np.zeros((4, 2)),
        method="lift",
        weights=np.ones(8),
        options=opts,
    )
    assert result.ok, result.diagnostics
    np.testing.assert_allclose(expected, result.u, rtol=0.0, atol=1e-10)
