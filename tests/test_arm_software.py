"""Artificial fixtures only. No mechanics, solvers, integrations or plotting."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from rechunk.arm.numerics import _armijo, integral, quadrature
from rechunk.arm.report import FIT, slope
from rechunk.arm.study import summarize, validate


def test_order_five_maps_to_unit_interval():
    rule = quadrature(5)
    assert len(rule) == 5
    assert all(0 < x < 1 and w > 0 for x, w in rule)
    for k in range(10):
        assert sum(w * x**k for x, w in rule) == pytest.approx(1 / (k + 1), abs=1e-14)


def test_taylor_remainder_for_polynomial_at_nonstationary_point():
    # f(x,y) = x^6 + y², evaluated at (1,1) and (3,-2).
    origin = np.array([1.0, 1.0])
    delta = np.array([2.0, -3.0])
    value = integral(lambda p: np.diag([30 * p[0] ** 4, 2.0]), origin, delta, 5)
    assert value + np.dot([6.0, 2.0], delta) == pytest.approx((3**6 + 4) - 2)


@pytest.mark.parametrize("factor", (0.0, -2.0))
def test_armijo_resolves_both_signs_of_roundoff(factor):
    # f(x) = 1 + x². A single ulp of noise in the constant residual
    # swamps the true change, even in the difference-of-squares formula.
    x = 2.0**-30
    r = np.array([x])
    next_x = factor * x
    noisy = np.nextafter(1.0, np.inf if factor == 0 else 0.0)
    test = _armijo(
        r,
        np.array([next_x - x]),
        2 * r,
        np.array([1.0, x]),
        np.array([noisy, next_x]),
        x,
        lambda _: np.array([[2.0]]),
        5,
    )
    expected = next_x**2 - x**2
    assert test["integrated"] and test["raw_change"] * expected < 0
    assert test["change"] == pytest.approx(expected, rel=1e-14, abs=0)
    assert test["accepted"] is (factor == 0.0)


def test_armijo_requires_sufficient_descent():
    def unused(_):
        pytest.fail("Well-resolved changes need no quadrature")

    r = np.array([1.0])
    for step, accepted in ((-1.0, True), (-1.99999, False), (1.0, False)):
        test = _armijo(r, np.array([step]), 2 * r, r, r + step, 1.0, unused, 5)
        assert test["accepted"] is accepted
    zero = _armijo(r, np.zeros(1), 2 * r, r, r, 1.0, lambda _: np.array([[2.0]]), 5)
    assert not zero["accepted"]


def test_fixed_interval_rejects_bad_rows():
    rows = [dict(epsilon=x, eerd=1.2 * x**2, status="resolved") for x in FIT]
    assert slope(rows)[0] == pytest.approx(2)
    assert slope(rows[1:])[0] is None
    assert slope(rows + rows[:1])[0] is None
    rows[-1]["eerd"] = -1.0
    assert slope(rows)[0] is None


def test_cannot_average_partial_pair_table():
    queries = [{"status": "ok"} for _ in range(16)]
    pairs = [dict(source=i, target=j, status="failed") for i, j in product(range(16), repeat=2)]
    assert summarize(queries, pairs, 0.1, {})["eerd"] is None
    with pytest.raises(ValueError):
        summarize(queries, pairs[1:] + pairs[-1:], 0.1, {})


def test_incomplete_table_separates_causes_from_dependencies():
    queries = [{"status": "ok"} for _ in range(16)]
    queries[0] = {"status": "failed", "reason": "assignment failure"}
    pairs = []
    for i, j in product(range(16), repeat=2):
        pair = {"source": i, "target": j, "status": "resolved"}
        if 0 in (i, j):
            pair.update(status="failed", reason="Missing assignment")
        elif (i, j) == (1, 2):
            pair.update(status="failed", reason="projection failure")
        pairs.append(pair)
    row = summarize(queries, pairs, 0.1, {})
    assert row["status"] == "incomplete" and row["eerd"] is None
    assert row["query_failure_reasons"] == {"assignment failure": 1}
    assert row["pair_failure_reasons"] == {"Missing assignment": 31, "projection failure": 1}


def test_reference_config():
    cfg = json.loads((Path(__file__).parents[1] / "configs" / "arm.json").read_text())
    validate(cfg)
    cfg["scales"].reverse()
    with pytest.raises(ValueError):
        validate(cfg)
