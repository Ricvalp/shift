"""Accounting and CLI fixtures. No plant, policy, training or media generation."""

import copy

import numpy as np
import pytest

from rechunk.__main__ import parser
from rechunk.io import write_json
from rechunk.recovery import cli, pushing
from rechunk.recovery.pushing_comparison import policy_comparison, teacher_comparison
from rechunk.recovery.students import _counted, cohorts
from rechunk.recovery.transport import Dynamics


def test_shooting_is_opt_in_and_plan_is_inert(tmp_path, capsys):
    dest = tmp_path / "output"
    command = ["recovery", "pushing", "--profile", "full", "--out", str(dest), "--plan"]
    old = cli.resolve(parser().parse_args(command), pushing)
    args = parser().parse_args(command + ["--shooting"])
    args.func(args)
    plan = capsys.readouterr().out
    assert "0 exact" in plan and "1 standard" in plan and "2 multistep" in plan
    assert cli.resolve(args, pushing) == dict(old, restarts=8, lm_steps=50)
    assert "restarts" not in old
    assert not dest.exists()


@pytest.mark.parametrize("changes", [dict(restarts=0), dict(lm_steps=-2), dict(restarts=1.1)])
def test_bad_budgets_rejected_on_plan(tmp_path, changes):
    config = tmp_path / "config.json"
    write_json(config, changes)
    dest = tmp_path / "output"
    args = parser().parse_args(
        ["recovery", "pushing", "--shooting", "--out", str(dest), "--plan", "--config", str(config)]
    )
    with pytest.raises(ValueError):
        args.func(args)
    assert not dest.exists()


@pytest.mark.parametrize(
    "task,flags",
    [
        ("pendulum", ["--shooting"]),
        ("pushing", ["--reuse-from", "never-open"]),
    ],
)
def test_bad_options_rejected(tmp_path, task, flags):
    args = parser().parse_args(["recovery", task, "--out", str(tmp_path), "--plan", *flags])
    with pytest.raises(ValueError, match="shooting"):
        args.func(args)


def _records():
    def row(i, value):
        return dict(
            id=i,
            time=i,
            condition="natural",
            query=np.full(8, i),
            actions=np.array([[value, 1], [value, 2], [0, 0]]),
        )

    return {
        "lift": {i: row(i, 3) for i in [3, 2, 1]},
        "direct": {2: row(2, 4)},
        "shooting": {i: row(i, 5) for i in [3, 1, 4]},
        "fixed": {},
    }


def _cohorts(labels):
    data = {"x": np.zeros((1, 10, 8)), "u": np.zeros((1, 9, 2))}
    return {name: (pairs, ids) for name, pairs, ids in cohorts(dict(B=2, H=3, K=1), data, labels)}


def test_shooting_intersection_is_sorted_independent_of_direct():
    arms = _cohorts(_records())
    assert len(arms) == 11
    assert arms["ReCHUNK"][1] == [1, 2, 3]
    assert arms["Shooting"][1] == [1, 3, 4]
    assert arms["Paired lift"][1] == arms["Paired direct"][1] == [2]
    (x, u), ids = arms["Matched PATCH"]
    (y, v), other_ids = arms["Matched shooting"]
    assert ids == other_ids == [1, 3]
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(x[:, 0], [1, 3])
    assert np.all(u[:, :2, 0] == 3) and np.all(v[:, :2, 0] == 5)
    np.testing.assert_array_equal(u[:, 2:], v[:, 2:])


@pytest.mark.parametrize("field", ["time", "query", "condition", "id", "actions"])
def test_corrupt_pair_rejected(field):
    labels = _records()
    r = labels["shooting"][1]
    if field == "actions":
        r[field][-1, 0] = 9
    else:
        r[field] = None
    with pytest.raises(ValueError, match="Inconsistent paired"):
        _cohorts(labels)


def test_disjoint_arms_keep_all_but_have_no_matched_examples():
    labels = _records()
    labels["shooting"] = {4: labels["shooting"][4]}
    arms = _cohorts(labels)
    assert arms["Matched PATCH"] == arms["Matched shooting"] == (None, [])
    assert arms["Shooting"][1] == [4]
    assert arms["ReCHUNK"][1] == [1, 2, 3]


def test_batched_counts_include_failed_calls():
    def fail(x, u):
        raise FloatingPointError

    model = Dynamics(lambda x, u: x, fail, np.ones(2), 1.0, 1)
    cost = {"model_calls": 0, "derivative_calls": 0}
    counted = _counted(model, cost)
    counted.step(None, np.ones(2))
    with pytest.raises(FloatingPointError):
        counted.jac(None, np.ones((8, 2)))
    assert cost == dict(model_calls=1, derivative_calls=8)


def test_teacher_denominators_include_failed_work_and_condition_on_acceptance():
    records = []
    for method, values in (("lift", [1, 4, None]), ("shooting", [None, 2, 3])):
        for i, v in enumerate(values):
            records.append(
                dict(
                    id=i,
                    method=method,
                    condition="assisted" if i == 1 else "natural",
                    time=i,
                    accepted=v is not None,
                    solver_seconds=1 if v else 10,
                    model_calls=1,
                    derivative_calls=2,
                    improved_at_k=bool(v),
                    helped=bool(v),
                    handoff_benefit=v,
                    end_benefit=v,
                    handoff_translation_benefit_m=v,
                    end_translation_benefit_m=v,
                    handoff_rotation_benefit_rad=v,
                    end_rotation_benefit_rad=v,
                )
            )
    rows = {(r["condition"], r["pool"]): r for r in teacher_comparison(records)}
    all_rows = rows["pooled", "all"]
    assert all_rows["proposals"] == 3 and all_rows["shared"] == 1
    assert all_rows["patch_acceptance"] == all_rows["shooting_acceptance"] == 2 / 3
    assert all_rows["shooting_solver_seconds"] == 4
    assert all_rows["delta_handoff_benefit"] == 0
    assert rows["pooled", "matched"]["delta_handoff_benefit"] == 2
    assert rows["natural", "matched"]["delta_handoff_benefit"] is None
    assert not rows["natural", "matched"]["available"]


def _trials():
    rows = []
    for name, n, success in (
        ("ReCHUNK", 5, [True, True, False]),
        ("Shooting", 7, [True, False, False]),
        ("Matched PATCH", 0, [True] * 3),
        ("Matched shooting", 0, [True] * 3),
    ):
        for group, split in enumerate(("nominal", "natural", "controlled")):
            for i, flag in enumerate(success):
                rows.append(
                    dict(
                        group=group,
                        row=i,
                        type=split,
                        phase="test",
                        draw=i,
                        policy=name,
                        distinct_labels=n,
                        fallback=n == 0,
                        success=flag,
                        final_success=flag and i == 0,
                    )
                )
    return rows


def test_contrasts_match_by_trial_and_suppress_bc_fallback():
    rows = list(policy_comparison(_trials()[::-1]))
    assert len(rows) == 6
    for r in rows:
        assert r["trials"] == 3
        if r["pool"] == "matched":
            assert not r["available"] and r["delta_success"] is None
            assert r["patch_final_success"] is None
        else:
            assert r["available"] and r["delta_success"] == 1 / 3
            assert r["patch_only_success"] == 1 and r["ties_success"] == 2
            assert r["delta_final_success"] == 0


def test_reject_duplicate_missing_or_changed_trial():
    rows = _trials()
    changed = copy.deepcopy(rows)
    changed[0]["draw"] = 10
    for invalid in (rows[1:], rows + [rows[0]], changed):
        with pytest.raises(ValueError):
            list(policy_comparison(invalid))
