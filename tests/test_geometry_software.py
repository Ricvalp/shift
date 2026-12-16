"""Invented linear systems only. No derivatives, plants, torch, solvers or simulations."""

import numpy as np
import pytest

from rechunk.geometry import Options
from rechunk.geometry.direct import stationarity
from rechunk.geometry.linear import Factor, Failure


def test_redundant_rows_with_mixed_term():
    metric = np.array([[3.0, 1.0, 0.0], [1.0, 5.0, 1.0], [0.0, 1.0, 2.0]])
    D = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    b = np.array([-1.0, -2.0])
    gradient = np.array([3.0, 0.0, -2.0])
    factor = Factor(metric, D)
    assert factor.rank == 1 and factor.nullity == 2 and len(factor.rows()) == 1
    sol = factor.solve(b, gradient)
    kkt = np.block([[metric, D[:1].T], [D[:1], np.zeros((1, 1))]])
    ref = np.linalg.solve(kkt, np.r_[-gradient, b[0]])
    np.testing.assert_allclose(sol.velocity, ref[:-1], atol=1e-13)
    np.testing.assert_allclose(D @ sol.velocity, b, atol=1e-13)
    np.testing.assert_allclose(
        metric @ sol.velocity + gradient + D.T @ sol.multiplier, 0, atol=1e-13
    )
    with pytest.raises(Failure, match="incompatible"):
        factor.solve([1, 1], gradient)


def test_empty_and_unique_and_unstable():
    d = Factor(np.eye(2), np.zeros((3, 2)))
    assert d.rank == 0
    np.testing.assert_allclose(d.solve([0, 0, 0], [1, 2]).velocity, [-1, -2])
    d = Factor(np.eye(2), [[1, 0], [0, 1], [1, 1]])
    assert d.summary["unique_tangent"]
    np.testing.assert_allclose(d.solve([1, 2, 3]).velocity, [1, 2])
    with pytest.raises(Failure, match="unstable_rank"):
        Factor(np.eye(2), np.diag([1.0, 1e-6]))
    with pytest.raises(Failure, match="conditioning"):
        Factor(np.diag([1.0, -1.0]), np.eye(2))


def test_kkt_active_normals_have_correct_sign():
    x = np.array([-1.0, 1.0, 0.0])
    bounds = (-np.ones(3), np.ones(3))
    D = np.array([[0.0, 0.0, 1.0]])
    residual, count = stationarity(np.array([1.0, -2.0, 3.0]), D, x, bounds, 1e-8)
    assert count == 2 and residual < 1e-12
    residual, _ = stationarity(np.array([-1.0, 2.0, 3.0]), D, x, bounds, 1e-8)
    assert residual > 1


def test_strict_preserves_rank_convention():
    opts = Options()
    assert opts.strict().rank_rtol == opts.rank_rtol
    assert opts.strict().rtol < opts.rtol
    with pytest.raises(ValueError):
        Options(max_step=0)
