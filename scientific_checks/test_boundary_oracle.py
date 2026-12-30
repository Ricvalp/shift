"""Operator-run validation of the independent, discrete pendulum oracle."""

import json
import math

import numpy as np
import pytest

from experiments.boundary import oracle
from experiments.boundary.oracle_strip import (
    INVERSE,
    LAMBDA,
    RESIDUAL,
    SQ,
    Strip,
    fill,
    inverse_substep,
)
from rechunk.recovery import pendulum as plant


def _rk4(x, u, h=0.01):
    """Vector RK stages independent of both scalar and batched code paths."""

    def f(z):
        return np.array([z[1], u - 9.81 * np.sin(z[0])])

    k1 = f(x)
    k2 = f(x + (h / 2) * k1)
    k3 = f(x + (h / 2) * k2)
    k4 = f(x + h * k3)
    return x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def _path(x, u):
    xs = [x]
    for v in u:
        xs.append(plant.exact_step(xs[-1], [v]))
    return np.asarray(xs)


def _witness(result, event):
    assert result[event] == "witness", result
    assert not result.get("contradictions")
    witness = result["witnesses"][event]
    u = np.asarray(witness["actions"])
    assert u.shape == (result["B"],)
    assert np.abs(u).max() <= result["cap"]
    x = _path(result["query"], u)
    a, w = (x[-1] - result["target"]) / plant.STATE_SCALE
    assert math.hypot(a, w) == pytest.approx(witness["fixed_error"], abs=1e-12)
    if event == "equality":
        assert math.hypot(a, w) <= result["equality_tol"]
    else:
        assert math.hypot(math.remainder(a, math.tau), w) <= result["eta"]
        if event == "full":
            refined = plant.refined(result["query"], u[:, None])
            a, w = (refined[-1] - result["target"]) / plant.STATE_SCALE
            assert math.hypot(math.remainder(a, math.tau), w) <= result["eta"]
            assert max(abs(refined[:, 1]).max(), abs(x[:, 1]).max()) <= result["envelope"]
    json.dumps(result, allow_nan=False)
    return u


def test_two_substep_jacobian_and_inverse():
    x = np.array([2.31, -1.95])
    u = 2.71
    half = _rk4(x, u)
    y = _rk4(half, u)
    np.testing.assert_allclose(plant.exact_step(x, [u]), y, rtol=0, atol=1e-14)
    prev, residual, _ = inverse_substep(*y, u)
    assert residual <= RESIDUAL
    np.testing.assert_allclose(prev, half, rtol=0, atol=1e-13)
    # A finite step of RK4 is not its own time reversal.
    assert np.linalg.norm(_rk4(y, u, h=-0.01) - half) > 1e-13
    a, b = plant.exact_jac(x, [u])
    h = 2e-6
    cols = []
    for z in np.eye(3):

        def step(t, z=z):
            q, v = x + t * z[:2], u + t * z[2]
            return _rk4(_rk4(q, v), v)

        cols.append((step(h) - step(-h)) / (2 * h))
    np.testing.assert_allclose(np.column_stack([a, b]), np.array(cols).T, rtol=0, atol=5e-10)


@pytest.mark.parametrize("x", [[-2.7, 7.9], [0.0, -1.3], [3.14, 0.0]])
def test_chronological_inverse_and_ordered_columns(x):
    n = 32
    u = np.random.default_rng(42).uniform(-4, 4, n)
    path = _path(x, u)
    a, b = plant.exact_jac(path[:-1], u[:, None])
    suffix = np.diag(1 / plant.STATE_SCALE)
    f = np.empty((2, n))
    for j in reversed(range(n)):
        f[:, j] = suffix @ b[j, :, 0]
        suffix = suffix @ a[j]
    bwd = -np.linalg.solve(suffix, f)
    bwd[1] /= SQ
    for m in (f, bwd):
        assert np.min(m[0]) > 0
        det = np.outer(m[0], m[1]) - np.outer(m[1], m[0])
        assert np.min(det[np.triu_indices(n, k=1)]) > 0
        assert np.linalg.norm(m, axis=0).max() < 2 * LAMBDA * INVERSE**64 / 9.81
    inv = Strip(path[-1], n, 4, backward=True)
    np.testing.assert_allclose(inv.evaluate(u), x / plant.STATE_SCALE, rtol=0, atol=2e-11)
    assert np.linalg.norm(inv.evaluate(u[::-1]) - x / plant.STATE_SCALE) > 1e-5
    for j in (0, 13, 31):
        v = np.eye(n)[j] * 1e-4
        fd = (np.array(inv.evaluate(u + v)) - inv.evaluate(u - v)) / 2e-4
        np.testing.assert_allclose(fd, bwd[:, j], rtol=0, atol=1e-9)


@pytest.mark.parametrize("backward", [False, True])
def test_knots_are_enclosed_from_both_sides(backward):
    strip = Strip([0.6, -1.4], 8, 3, backward=backward)
    for side in (0, 1):
        for t in (0, 2 - 1e-12, 2, 2 + 1e-12, 8):
            a, w = strip.evaluate(fill(8, 3, t, side))
            edge = strip.edge(side, a)
            assert edge.lower <= t <= edge.upper
            assert abs(edge.speed - w) <= edge.error
            lo, hi = strip.enclosure(a - 1e-6, a + 1e-6)
            assert lo <= w <= hi


@pytest.mark.parametrize("n", [2, 4, 8, 16, 32, 64])
def test_known_interior_endpoint_and_short_split(n):
    x = [0.0, 0.0]
    u = np.linspace(-0.2, 0.5, n)
    target = _path(x, u)[-1]
    result = oracle.audit(x, target, n, 3, 0.01, 12.0)
    _witness(result, "equality")
    _witness(result, "full")
    if n <= 32:
        assert result["interior"] and result["tangent"]["all_velocities"]
        split = oracle.audit(x, target, n, 3, 0.01, 12.0, split=True)
        _witness(split, "equality")
        assert split["criterion"] == "split_intersection"
    else:
        assert result["criterion"] == "split_intersection"
        assert result["work"]["inverse"]["max_inverse_residual"] <= RESIDUAL
        meeting = result["branches"][0]["equality_search"]["meeting"]
        actions = result["witnesses"]["equality"]["actions"]
        # Concatenate in forward time. Reversing the second half would
        # generally fail this comparison against the inverse reconstruction.
        middle = _path(x, actions[:32])[-1]
        assert abs(middle[0] - meeting["angle"]) < 1e-8
        inv = Strip(target, 32, 3.0, backward=True)
        np.testing.assert_allclose(
            inv.evaluate(actions[32:]), middle / plant.STATE_SCALE, rtol=0, atol=1e-8
        )


def test_known_two_step_solution_and_minimum_peak():
    x = [1.4, -0.5]
    u = np.array([1.37, -2.24])
    target = _path(x, u)[-1]
    result = oracle.audit(x, target, 2, 3.0, 0.001, 12.0)
    got = _witness(result, "equality")
    np.testing.assert_allclose(got, u, rtol=0, atol=1e-8)
    bracket = oracle.margin(x, target, 2, maximum=4, iterations=8)
    assert bracket["status"] == "bracketed", bracket
    assert bracket["lower"] <= 2.24 <= bracket["upper"]
    assert bracket["upper"] - bracket["lower"] <= 4 / 2**8
    assert oracle.margin(x, target, 2, maximum=1)["status"] == "above_range"


def test_one_step_grid_at_original_and_expanded_limits():
    x = np.array([0.5, 0.1])
    target = plant.exact_step(x, [3.754321])
    baseline = plant.one_step(x, target, 1e-5, 9.0)
    result = oracle.audit(x, target, 1, 3.0, 1e-5, 9.0)
    for key, value in baseline.items():
        if isinstance(value, str):
            assert result[key] == value
        else:
            assert result[key] == pytest.approx(value, abs=1e-14, rel=0)
    assert result["tolerance"] == "excluded"
    result = oracle.audit(x, target, 1, 4.0, 1e-5, 9.0)
    _witness(result, "equality")
    _witness(result, "full")


def test_outside_center_but_inside_ball():
    x = np.array([0.0, 0.0])
    target = _path(x, [3] * 4)[-1] + [0.001, 0.0]
    result = oracle.audit(x, target, 4, 3, 0.002, 9)
    assert result["equality"] == "excluded"
    _witness(result, "full")


@pytest.mark.parametrize("n", [1, 2, 32, 64])
def test_other_winding_only(n):
    x = [0.0, 0.0]
    target = [math.tau, 0.0]
    result = oracle.audit(x, target, n, 3.0, 0.01, 12.0)
    assert result["equality"] == "excluded", result
    _witness(result, "full")
    assert result["winding"] == -1


@pytest.mark.parametrize("n", [1, 2, 16, 64])
def test_impossible_speed_and_singleton_box(n):
    result = oracle.audit([0, 0], [0.0, 40.0], n, 4.0, 1e-4, 50)
    assert [result[k] for k in oracle.EVENTS] == ["excluded"] * 3, result
    assert result["evidence"] == "numerical"
    result = oracle.audit([0.0, 0.0], [0, 0], n, 0.0, 0.01, 12)
    _witness(result, "equality")
    _witness(result, "full")


def test_budget_or_unavailable_refinement_never_implies_impossibility(monkeypatch):
    # Slightly above a reachable upper edge. Radius too small to touch the
    # edge, yet the initial per-knot Lipschitz bounds cannot resolve the gap.
    strip = Strip((0, 0), 4, 3)
    a, w = strip.curve(1, 1.5)
    result = oracle.audit([0, 0], [a, SQ * (w + 1e-5)], 4, 3, 1e-8, 9, budget=0)
    assert result["budget_limited"]
    assert result["tolerance"] == "unresolved"
    assert result["full"] == "unresolved"

    def failure(*args):
        raise FloatingPointError("refined failed")

    monkeypatch.setattr(plant, "refined", failure)
    result = oracle.audit([0, 0], [0, 0], 4, 3, 1e-5, 9)
    _witness(result, "tolerance")
    assert result["full"] == "unresolved"
    assert "refined_failure" in result["branches"][0]


def test_speed_envelope_is_separate_and_diagram_is_physical():
    x = [0.0, 1.0]
    target = _path(x, [0.0] * 8)[-1]
    result = oracle.audit(x, target, 8, 3, 0.01, 0.5)
    _witness(result, "equality")
    _witness(result, "tolerance")
    assert result["full"] == "excluded"
    diagram = oracle.strip_data(x, target, 8, 3.0, samples=4)
    np.testing.assert_allclose(diagram["forward_L"][0], _path(x, [-3.0] * 8)[-1])
    np.testing.assert_allclose(diagram["forward_R"][-1], _path(x, [3.0] * 8)[-1])
    assert diagram["backward_L"] is None
