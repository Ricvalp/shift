"""Evaluation bookkeeping on invented data and mocked dynamics only."""

import numpy as np
import pytest

from experiments.pendulum_students import eval_diagnostics as diag
from experiments.pendulum_students import evaluation as ev


def test_pre_action_scoring_hold_and_censoring():
    n = 125
    x = np.zeros((n + 1, 2))
    u = np.zeros((n, 1))
    u[[0, -1], 0] = [3.0, -3.0]
    # The unscored terminal state is down. The previous 100 states are up.
    x[25:-1, 0] = 3 * np.pi
    x[3, 0] = -np.pi
    m = ev._metrics(x, u)
    assert m["upright_steps"] == 101 and m["hold"]
    assert m["capture_s"] == 25 * 0.02 and m["first_upright_s"] == 3 * 0.02
    assert m["saturation"] == 2 / n and m["occupancy"] == 101 / n
    x[25, 0] = 0.0
    m = ev._metrics(x, u)
    assert not m["hold"] and m["capture_s"] is None and m["capture_censored"]
    x[:-1, 0] = 0.0
    x[-1, 0] = np.pi
    m = ev._metrics(x, u)
    assert m["first_upright_s"] is None and m["first_censored"]
    assert m["upright_steps"] == 0


def test_variable_windows_replan_and_deadlines(monkeypatch, tmp_path):
    # This synthetic accumulator enters no physical solver.
    def step(state, action):
        assert np.all(np.abs(action) <= 3)
        return state + np.column_stack((action[:, 0], np.ones(len(action))))

    calls = []

    def policy(state):
        assert state.shape[1:] == (2,)
        calls.append(state.copy())
        return np.tile([5.0, -2.0, 1.0, -4.0, -7.0, -7.0], (len(state), 1))

    monkeypatch.setattr(ev.plant, "exact_step", step)
    cases = [
        {"case": i, "theta": float(i), "omega": 0.0, "steps": n} for i, n in enumerate([5, 2, 9])
    ]
    arr = ev._rollout(cases, policy, 6, 4)
    assert [len(c) for c in calls] == [3, 2, 1]
    np.testing.assert_array_equal(calls[1], [[-1.0, 4.0], [1.0, 4.0]])
    np.testing.assert_array_equal(calls[2], [[0.0, 8.0]])
    ev._save(tmp_path, arr)
    loaded = ev.paths(tmp_path, [1, 0, 2])
    for c in cases:
        i, n = c["case"], c["steps"]
        x, u = loaded[i]
        want = np.array([3, -2, 1, -3] * 3)[:n]
        np.testing.assert_array_equal(u[:, 0], want)
        np.testing.assert_array_equal(x[:, 1], np.arange(n + 1))
        np.testing.assert_array_equal(x[:, 0], np.r_[i, i + np.cumsum(want)])
    with pytest.raises(IndexError):
        ev.path(tmp_path, -1)


def test_checks_before_step(monkeypatch):
    def forbidden(*args):
        pytest.fail("Stepped invalid case or action")

    monkeypatch.setattr(ev.plant, "exact_step", forbidden)
    cases = [{"case": 0, "steps": 9, "theta": 1.0, "omega": 1.0}]
    with pytest.raises(ValueError, match="K"):
        ev._rollout(cases, forbidden, 1, 2)
    with pytest.raises(ValueError, match="shape|output"):
        ev._rollout(cases, lambda _: np.arange(4), 4, 1)
    with pytest.raises(FloatingPointError):
        ev._rollout(cases, lambda _: np.array([[1.0, np.inf]]), 2, 1)


def test_periodic_nearest_and_regions():
    search = diag._index(np.array([[0.0, 0.0], [np.pi, 1.0]]))
    x = np.array([[-1e-4, 0.0], [3 * np.pi, 1.0], [np.pi, 0.0]])
    got = search(x)
    np.testing.assert_allclose(got, [1e-4, 0.0, 1 / np.sqrt(9.81)], atol=1e-13)
    rows = diag._coverage(
        x, np.zeros(3), np.array([3.0, 1.0, 0.0]), np.array([4.0, 1.0, 0.0]), got, 0.1
    )
    by_name = {r["region"]: r for r in rows}
    assert by_name["near"]["n"] == 2
    assert by_name["near"]["outside_fraction"] == 0.5
    assert by_name["far"]["raw_rmse"] == 4.0
    assert by_name["far"]["rmse"] == 3.0
    assert by_name["balance"]["n"] == 1


def test_feedback_jacobian_requires_a_fixed_point_and_both_sides(monkeypatch):
    monkeypatch.setattr(
        diag.plant, "exact_jac", lambda x, u: (np.diag([0.3, 0.4]), np.array([[0.5], [0.0]]))
    )

    def policy(x):
        return (0.4 * (x[:, 0] - np.pi) + x[:, 1])[:, None]

    local, _ = diag._sensitivity(policy)
    assert local["linearization_valid"] and local["spectral_radius"] == pytest.approx(0.5)
    biased, _ = diag._sensitivity(lambda q: policy(q) + 0.15)
    assert not biased["linearization_valid"] and not biased["upright_fixed"]
    kink, _ = diag._sensitivity(lambda q: abs(policy(q)))
    assert not kink["linearization_valid"] and not kink["feedback_smooth"]


def test_boundary_diagnostic_excludes_short_branches_and_preserves_query():
    data = {"x": np.zeros((1, 500, 2))}
    data["x"][0, 400] = [3.0, 1.0]
    starts = [
        {
            "start": i,
            "time": t,
            "episode": 0,
            "episode_id": 5,
            "radius": 0.5,
            "redraws": 1,
            "query": [1e-20, 2.0],
        }
        for i, t in enumerate((400, 401))
    ]
    [case] = list(ev._boundary_cases(starts, data))
    assert case["source_start"] == 0 and case["time"] == 400
    assert case["role"] == "boundary" and case["episode"] < 0
    assert case["query"].tolist() == [1e-20, 2.0]
    assert case["delta"].tolist() == [-3.0, 1.0]
