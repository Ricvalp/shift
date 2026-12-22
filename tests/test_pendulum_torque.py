"""Torque bounds and paired counting on invented inputs only."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.pendulum_torque import TorqueLift, one_step_lower_bound, summarize
from rechunk.geometry.linear import Failure


@pytest.mark.parametrize("sign", [-1, 1])
def test_torque_box_uses_the_original_action_scale(sign):
    lift = TorqueLift.__new__(TorqueLift)
    lift.dyn = SimpleNamespace(limit=3.0)
    lift.require_bounds(sign * np.array([[0.0], [3.5], [4.0]]) / 3)
    with pytest.raises(Failure) as err:
        lift.require_bounds(sign * np.array([[2.0], [4.0001], [1.0]]) / 3)
    assert err.value.reason == "bounds"


def test_one_step_bound_accounts_for_the_extra_unit_of_torque():
    start = {"one_step_lower_bound": 0.12, "one_step_lipschitz": 0.04}
    assert one_step_lower_bound(start) == pytest.approx(0.08)


def _pair(start, horizon, recovered_3, peak_4, *, useful_3=False, useful_4=False):
    return {
        "start": start,
        "horizon": horizon,
        "recovered_3": recovered_3,
        "recovered_4": peak_4 is not None,
        "useful_3": useful_3,
        "useful_4": useful_4,
        "peak_4": peak_4,
        "reason_3": "ok" if recovered_3 else "bounds",
        "reason_4": "ok" if peak_4 is not None else "bounds",
    }


def test_paired_coverage_counts_distinct_starts_across_horizons():
    pairs = [
        # A change in the successful horizon is neither a loss nor a gain overall.
        _pair(0, 8, True, None, useful_3=True),
        _pair(0, 16, False, 2.8, useful_4=True),
        # One new start with two successes, one exactly at the original limit.
        _pair(1, 8, False, 3.5, useful_4=True),
        _pair(1, 16, False, 3.0, useful_4=True),
        _pair(2, 8, True, None),
        _pair(2, 16, True, None, useful_3=True),
        _pair(3, 8, True, 2.9, useful_4=True),
        _pair(3, 16, True, 2.6, useful_3=True, useful_4=True),
        # A low peak on a failed replay cannot explain this start's gain.
        {**_pair(4, 8, False, None), "peak_4": 2.7, "reason_4": "model_miss"},
        _pair(4, 16, False, 3.6),
        _pair(5, 8, False, None),
        _pair(5, 16, False, None),
    ]
    fields = (
        "horizon",
        "starts",
        "recovered_3",
        "recovered_4",
        "gained",
        "lost",
        "useful_3",
        "useful_4",
        "gained_within_3",
    )
    assert [tuple(row[k] for k in fields) for row in summarize(pairs)] == [
        (8, 6, 3, 2, 1, 2, 1, 2, 0),
        (16, 6, 2, 4, 3, 1, 2, 3, 2),
        ("any", 6, 3, 4, 2, 1, 3, 3, 1),
    ]
