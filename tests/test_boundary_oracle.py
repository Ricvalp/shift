"""Pure algebra and mocked results. No physical map or optimizer calls."""

import json
import math
from types import SimpleNamespace

import pytest

from experiments.boundary import oracle
from experiments.boundary.oracle_strip import Indeterminate, _root, fill


def test_ordered_fill_knots_and_time_order():
    assert fill(4, 3.0, 0) == [-3.0] * 4
    assert fill(4, 3.0, 4) == [3.0] * 4
    assert fill(4, 3.0, 1.25) == [3.0, -1.5, -3.0, -3.0]
    assert fill(4, 4.0, 1.25, right=True) == [-4.0, -4.0, -2.0, 4.0]
    assert fill(4, 4.0, 2, right=True) == [-4.0, -4.0, 4.0, 4.0]
    with pytest.raises(ValueError):
        fill(4, 1.0, -0.5)


def test_sign_bracket_needs_no_monotonicity():
    def poly(t):
        return (t - 0.1) * (t - 0.5) * (t - 0.8)

    t, limits = _root(poly, 0, 0, 1, poly(0), poly(1), 1e-12)
    assert limits[0] <= t <= limits[1] and abs(poly(t)) < 1e-12
    with pytest.raises(Indeterminate):
        _root(poly, 1, 0, 1, poly(0), poly(1), 1e-12)


@pytest.mark.parametrize(
    "results, expected",
    [
        (["witness"], (0, 0, "zero")),
        (["excluded", "excluded"], (8, None, "above_range")),
        (["excluded", "unresolved"], (0, None, "unresolved")),
        (["unresolved", "witness"], (None, 8, "unresolved")),
        (["excluded", "witness", "witness", "unresolved"], (0, 4, "unresolved")),
        (["excluded", "witness", "excluded", "witness"], (4, 6, "bracketed")),
    ],
)
def test_capacity_never_updates_on_unresolved(results, expected):
    calls = []

    def probe(cap):
        calls.append(cap)
        return results[len(calls) - 1]

    assert oracle._bisect_capacity(probe, 8, 2) == expected
    assert len(calls) == len(results)


def test_a_missed_winding_cannot_exclude_the_wrapped_event():
    ctx = oracle._Audit((0, 0), (0, 0), 16, 3, 0.1, 5, 1e-8, 1, False)
    ctx.branch(0).update(equality="excluded", tolerance="excluded")
    ctx.branch(-1)
    out = ctx.finish()
    assert out["equality"] == "excluded"
    assert out["tolerance"] == out["full"] == "unresolved"
    json.dumps(out, allow_nan=False)


def test_representatives_use_inverse_padding():
    ctx = SimpleNamespace(eta=0.1, tol=1e-8, equality_only=False)
    f = SimpleNamespace(domain=(6.8, 7.1), pad=1e-10)
    b = SimpleNamespace(domain=(-0.1, 0.1), pad=1e-10, n=32)
    assert list(oracle._representatives(f, b, ctx)) == [0, 1]
    ctx.eta = 0.01
    assert list(oracle._representatives(f, b, ctx)) == [0]


def test_touching_intervals_are_not_pruned_by_subtraction_roundoff():
    # Mock strips whose angle domains and scaled speed ranges both miss
    # contact by one floating-point spacing. No replay or inverse calls.
    ctx = oracle._Audit((0, 0), (0, 0), 64, 3, 0, 5, 1e-8, 0, False)
    f = SimpleNamespace(domain=(1.0, 2.0), pad=0.0, n=32, enclosure=lambda a, b: (-1.0, 1.0))
    b = SimpleNamespace(
        domain=(math.nextafter(2.0, math.inf), 3.0),
        pad=0.0,
        n=32,
        enclosure=lambda a, b: (math.nextafter(1.0, math.inf), 2.0),
    )
    row = ctx.branch(0)
    oracle._intersection(ctx, f, b, row, "tolerance", 0.0)
    assert row["tolerance"] == "unresolved"
    assert ctx.out["budget_limited"]
    b.enclosure = lambda a, b: (1.01, 2.0)
    row = ctx.branch(0)
    oracle._intersection(ctx, f, b, row, "tolerance", 0.0)
    assert row["tolerance"] == "excluded"


def test_unsupported_map_and_horizon_fail_before_simulation(monkeypatch):
    def forbidden(*args):
        pytest.fail("No simulation permitted")

    monkeypatch.setattr(oracle.plant, "exact_step", forbidden)
    assert oracle.audit([0, 0], [1, 1], 48, 3.0, 0.01, 5)["full"] == "unsupported"
    monkeypatch.setattr(oracle.plant, "DT", 0.1)
    assert oracle.audit([0, 0], [1, 1], 16, 3.0, 0.01, 5)["equality"] == "unsupported"
