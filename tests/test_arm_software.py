"""Artificial fixtures only. No mechanics, solvers, integrations or plotting."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from rechunk.arm.numerics import integral, quadrature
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


def test_reference_config():
    cfg = json.loads((Path(__file__).parents[1] / "configs" / "arm.json").read_text())
    validate(cfg)
    cfg["scales"].reverse()
    with pytest.raises(ValueError):
        validate(cfg)
