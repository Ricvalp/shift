"""Invented matrices and mocked solver routing. No dynamics or teacher runs."""

from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from rechunk.geometry.box import box_qp
from rechunk.geometry.linear import Failure
from rechunk.geometry.options import Options
from rechunk.recovery import bounded
from rechunk.recovery.transport import BoundedSystem


def _adapter():
    # Deliberately skip the constructor, which would evaluate a dynamics map.
    sys = object.__new__(BoundedSystem)
    sys.dyn = SimpleNamespace(limit=0.25)
    sys.expert = np.array([[0.8, 0.0], [0.0, -0.9]])
    sys.options = Options()
    sys.log = dict(model_calls=3, derivative_calls=0)
    return sys


def test_step_major_box_with_two_components_and_redundant_endpoint():
    sys = _adapter()
    x = sys.expert.ravel()
    lo, hi = sys.box()
    np.testing.assert_array_equal(hi, [1.0] * 4)
    np.testing.assert_array_equal(lo, -hi)
    # Force opposite faces at different times. Clipping the free solution
    # would violate the first two equalities. Row 3 is their sum.
    J = np.array([[1.0, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]])
    G = np.diag([1.0, 2.0, 2.0, 1.0])
    g = np.array([-0.2, 0.0, 0.0, 0.3])
    b = np.array([0.4, -0.3, 0.1])
    y, qp = box_qp(G, g, J, b, x, lo, hi, sys.options)
    np.testing.assert_allclose(y.reshape(sys.expert.shape), [[1.0, -0.2], [0.2, -1.0]], atol=1e-13)
    np.testing.assert_allclose(J @ (y - x), b, atol=1e-13)
    assert bounded._faces(sys, y) == {0, 3}
    assert qp["lower"] == [3] and qp["upper"] == [0]
    assert min(qp["bound_dual"]) > 0 and qp["stationarity"] < 1e-12
    z, _ = box_qp(G, np.zeros(4), J, -b, y, lo, hi, sys.options)
    assert not bounded._faces(sys, z)
    with pytest.raises(Failure, match="incompatible"):
        box_qp(G, g, J, b + [0, 0, 0.01], x, lo, hi, sys.options)


def test_next_float_outside_the_box_fails_without_clipping():
    sys = _adapter()
    u = sys.expert.copy()
    u[1, 0] = np.nextafter(1.0, np.inf)
    with pytest.raises(Failure, match="bounds"):
        sys.require_bounds(u)
    assert u[1, 0] * sys.dyn.limit > sys.dyn.limit


def test_interior_acceptance_can_follow_a_rejected_bound_trial(monkeypatch):
    sys = _adapter()
    expected = sys.expert.copy()
    expected[0, 0] = 0.95

    def smooth(system, grid):
        assert grid is None
        rejected = dict(accepted=False, reason="bounds")
        accepted = dict(accepted=False, repairs=1)
        system.log.update(trace=[rejected, accepted], accepted_steps=1, rejected_steps=1)
        system.require_bounds(np.ones_like(expected))  # interior trial stage at a face
        system.require_bounds(expected)  # final accepted endpoint
        accepted["accepted"] = True
        return expected

    monkeypatch.setattr(bounded, "continuation", smooth)
    monkeypatch.setattr(bounded, "constrained", lambda _: pytest.fail("unnecessary retry"))
    assert bounded.constrained_patch(sys, perf_counter()) is expected
    assert sys.log["smooth_reason"] == "ok" and not sys.log["bounded_attempted"]
    assert sys.log["min_slack"] == pytest.approx(0.0125)
    assert sys.log["entries"] == sys.log["active_bounds"] == 0
    assert sys.log["attempts"][0]["rejection_counts"] == {"bounds": 1}


@pytest.mark.parametrize("reason", ["incompatible", "rank_change", "integration", "repair"])
def test_stale_bound_does_not_hide_unrelated_failure(monkeypatch, reason):
    sys = _adapter()

    def smooth(system, grid):
        trace = [dict(accepted=False, reason=r) for r in ("bounds", reason)]
        system.log.update(trace=trace, accepted_steps=0, rejected_steps=2)
        raise Failure(reason)

    monkeypatch.setattr(bounded, "continuation", smooth)
    monkeypatch.setattr(bounded, "constrained", lambda _: pytest.fail("unrelated retry"))
    with pytest.raises(Failure, match=reason):
        bounded.constrained_patch(sys, perf_counter())
    assert sys.log["smooth_reason"] == reason and not sys.log["bounded_attempted"]
    assert sys.log["active_bounds"] is None


@pytest.mark.parametrize("failure", [False, True])
def test_retry_retains_seed_and_both_costs(monkeypatch, failure):
    sys = _adapter()
    expert = sys.expert.copy()
    expected = np.array([[1.0, 0.0], [0.1, -0.1]])

    def smooth(system, grid):
        trace = [dict(accepted=False, reason="bounds")]
        system.log.update(
            trace=trace, accepted_steps=0, rejected_steps=1, model_calls=9, derivative_calls=5
        )
        raise Failure("bounds", s=0.25)

    def bounded_path(system):
        np.testing.assert_array_equal(system.expert, expert)
        dual = dict(stationarity=1e-14, complementarity=0.0, dual_violation=0.0)
        part = dict(dual, predictor=dict(dual, equality=1e-15))
        system.log.update(
            model_calls=20,
            derivative_calls=12,
            trace=[
                dict(
                    accepted=True,
                    full={"slack": 0.01},
                    first=dict(part, slack=0.02, after_repair=1e-12),
                    second=dict(part, slack=0.0, after_repair=1e-14),
                )
            ],
            accepted_steps=1,
            rejected_steps=0,
            entries=1,
            releases=0,
            repairs=1,
        )
        if failure:
            raise Failure("qp_failed")
        return expected

    monkeypatch.setattr(bounded, "continuation", smooth)
    monkeypatch.setattr(bounded, "constrained", bounded_path)
    if failure:
        with pytest.raises(Failure, match="qp_failed"):
            bounded.constrained_patch(sys, perf_counter())
        assert sys.log["active_bounds"] is None and sys.log["bounded_failure"] == "qp_failed"
    else:
        assert bounded.constrained_patch(sys, perf_counter()) is expected
        assert sys.log["active_bounds"] == 1 and sys.log["bounded_failure"] is None
    assert sys.log["bounded_attempted"] and sys.log["smooth_reason"] == "bounds"
    assert sys.log["min_slack"] == 0.0 and sys.log["entries"] == 1
    assert sys.log["bounded_max_residuals"]["projection_after_repair"] == 1e-12
    attempts = sys.log["attempts"]
    assert [a["stage"] for a in attempts] == ["smooth", "bounded"]
    assert [a["model_calls"] for a in attempts] == [9, 11]
    assert [a["derivative_calls"] for a in attempts] == [5, 7]
    assert [a["rejected_steps"] for a in attempts] == [1, 0]
    assert [a["accepted_steps"] for a in attempts] == [0, 1]
    assert attempts[0]["min_slack"] == pytest.approx(0.025)
    assert all(a["seconds"] >= 0 for a in attempts)
    assert "bounded_progress" not in sys.log and "bounded_max_steps" not in sys.log


@pytest.mark.parametrize("cap", [512, 2048])
@pytest.mark.parametrize("failure", [False, True])
def test_budget_changes_only_bounded_attempt_and_preserves_progress(monkeypatch, cap, failure):
    sys = _adapter()
    original = sys.options = Options(max_steps=128, max_step=0.25, max_retries=8)

    def smooth(system, grid):
        assert system.options is original
        system.log.update(
            trace=[dict(accepted=False, reason="bounds")],
            accepted_steps=0,
            rejected_steps=1,
        )
        raise Failure("bounds")

    def invented_path(system):
        assert system.options == replace(original, max_steps=cap)
        # A rejected trial is not a step. Each accepted trial contributes
        # exactly one count, despite retaining both half steps.
        dual = dict(stationarity=0.0, complementarity=0.0, dual_violation=0.0)
        part = dict(dual, predictor=dict(dual, equality=0.0), after_repair=0.0, slack=0.01)
        n = cap if failure else 129
        trace = [dict(accepted=False, reason="step_disagreement")]
        trace.extend(
            dict(accepted=True, end=i / (cap + 1 if failure else n), first=part, second=part)
            for i in range(1, n + 1)
        )
        system.log.update(trace=trace, accepted_steps=n, rejected_steps=1)
        if failure:
            raise Failure("integration", detail="accepted step limit", s=trace[-1]["end"])
        return system.expert

    monkeypatch.setattr(bounded, "continuation", smooth)
    monkeypatch.setattr(bounded, "constrained", invented_path)
    if failure:
        with pytest.raises(Failure, match="integration"):
            bounded.constrained_patch(sys, perf_counter(), bounded_max_steps=cap)
        assert sys.log["bounded_progress"] == {"128": 128 / (cap + 1), "512": 512 / (cap + 1)}
    else:
        result = bounded.constrained_patch(sys, perf_counter(), bounded_max_steps=cap)
        assert result is sys.expert
        assert sys.log["bounded_progress"] == {"128": 128 / 129}
    assert sys.log["bounded_max_steps"] == cap
    assert sys.options is original


@pytest.mark.parametrize("cap", [True, 0, -1, 512.0])
def test_invalid_retry_budget_rejected_before_first_attempt(monkeypatch, cap):
    monkeypatch.setattr(bounded, "_attempt", lambda *a, **k: pytest.fail("unexpected solve"))
    with pytest.raises(ValueError, match="max_steps"):
        bounded.constrained_patch(_adapter(), perf_counter(), bounded_max_steps=cap)
