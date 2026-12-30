"""Software tests only. No scientific fixtures, plant calls, coefficient measurements or plots."""

import numpy as np
import pytest

from experiments.boundary import scaling
from experiments.boundary.local_derivatives import Jet, kkt
from experiments.boundary.local_fixture import finite_qp
from experiments.boundary.local_fresh import _box_uncertainty, excess, projections, statistics


def test_full_square_complementarity_covers_both_contact_signs():
    lo, hi = np.full(3, -2.0), np.full(3, 2.0)
    cert = dict(lower=[2], upper=[0], bound_dual=[2.5, 0.25])
    assert _box_uncertainty(cert, np.array([2.0, 0.5, -2.0]), lo, hi) == 0
    u = np.array([1.5, 0.0, -1.75])
    assert _box_uncertainty(cert, u, lo, hi) == 2 * (2.5 * 0.25 + 0.25 * 0.5)
    assert _box_uncertainty(dict(lower=[], upper=[], bound_dual=[]), u, lo, hi) == 0


def test_refinement_still_distinct_at_machine_floors():
    for scale in (0.5, 1e-12):
        coarse, floors = scaling._tolerances(scale, False)
        fine, _ = scaling._tolerances(scale, True)
        assert all(coarse[k] == 4 * fine[k] for k in coarse)
        assert bool(floors) == (scale < 1e-8)
        for kind in ("constrained", "shared", "waypoint", "lift", "direct"):
            flags = scaling._precision_flags(scale, kind)
            assert flags["precision_limited"] == bool(floors)


def test_ordered_gap_signed_full_square():
    x, y, f = map(np.array, ([1.0, 4.0], [1.0, 2.0], [2.0, 4.0]))
    assert excess(x, y, f) == pytest.approx(3.0)
    assert excess(x, f, y) == pytest.approx(-3.0)
    assert excess(x, x, x) == 0


def test_missing_law_never_becomes_zero():
    labels = dict(ok=np.array([False, False]), u=np.zeros((2, 6)), x=np.zeros((2, 2)))
    pairs = projections(labels, None, None, None, None)
    assert pairs["weights"].shape == (2, 2)
    assert np.sum(pairs["weights"]) == 1.0
    assert statistics(pairs)["eerd"] is None
    assert statistics(pairs)["unavailable_mass"] == 1.0


def test_kkt_layout_and_sine_chain():
    M = np.broadcast_to(np.eye(4), (2, 4, 4))
    J = np.arange(16.0).reshape(2, 2, 4)
    K = kkt(M, J)
    np.testing.assert_array_equal(K[:, 4:, :4], J)
    np.testing.assert_array_equal(K, K.transpose(0, 2, 1))
    v = Jet(np.array([0.0, np.pi / 2]), np.array([[2.0, -3.0], [2.0, -3.0]]), np.ones((2, 2, 2)))
    w = v.sin()
    np.testing.assert_allclose(w.second[0], np.ones((2, 2)))
    np.testing.assert_allclose(w.second[1], [[-4.0, 6.0], [6.0, -9.0]])


def test_weighted_difference_operator_handles_empty_multiplier_sets():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    v = np.array([[1.0, -2.0], [-1.0, 4.0], [2.0, 0.0], [-5.0, -7.0]])
    Q = np.array([[3.0, 0.2], [0.2, 1.0]])
    diff = v[None] - v[:, None]
    result = finite_qp(p, Q, diff, np.empty((0, 2)), np.empty((0, 4)), inward=True)
    assert result["ok"] and result["interpretation"] == "sharp"
    assert result["coefficient"] < 1e-22
    assert np.max(abs(result["v"] - (v - p @ v))) < 1e-11
    with pytest.raises(ValueError):
        finite_qp(2 * p, Q, diff, np.empty((0, 2)), np.empty((0, 4)), inward=True)


def test_dependent_rows_and_ties_limit_interpretation():
    params = ([0.6, 0.4], [[3.0]], np.zeros((2, 2, 1)), [[2.0], [1.0]], [[4.0, 4.0], [0.0, 3.0]])
    r = finite_qp(*params, inward=True)
    assert r["ok"] and r["active_rank"] == 1
    assert r["maximizers"] == [[0, 1], [1]] and r["interpretation"] == "lower_bound"
    assert finite_qp(*params, inward=False)["interpretation"] == "unavailable"


def test_separate_profiles_and_missing_slope_windows():
    pilot = scaling.tasks(True)
    assert "w0-j0" in pilot and "w0-j0-biased" not in pilot
    assert set(pilot) < set(scaling.tasks(False, True))
    assert "w2-j7-biased" in scaling.tasks(False, True)
    base = dict(study="mock", law="mock", slot=9, n=3, method="mock", noise=False, available=True)
    rows = [dict(base, j=j, eps=1 / (j + 1), eerd=0.0) for j in (0, 1, 3)]
    result = list(scaling.slope_windows(rows))
    assert [r["status"] for r in result] == ["noise", "incomplete"]
    assert all(r["slope"] is None for r in result)


def test_panel_selection_is_independent_of_label_outcomes():
    base = dict(condition=3.0, eligible=True, rho_lin=0.3, inward=True)
    rows = [
        dict(base, anchor=1, B=32, active_count=2, solver="failed"),
        dict(base, anchor=2, B=32, active_count=3, solver="ok"),
        dict(base, anchor=3, B=64, active_count=8),
        dict(base, anchor=4, B=64, active_count=10),
        dict(base, anchor=5, B=16, active_count=0),
        dict(base, anchor=6, B=8, active_count=8, inward=False, eligible=False),
    ]
    assert [r["anchor"] for r in scaling._choice(rows)] == [1, 3, 5, 4, 6]
