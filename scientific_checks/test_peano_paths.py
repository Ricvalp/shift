"""Small CPU integration checks for the exact pusher. No policy fits or tracking."""

import numpy as np
import pytest

from experiments.peano import design, pushing, pushing_jobs, pushing_paths
from experiments.peano.__main__ import parser
from rechunk.io import write_csv
from rechunk.recovery import pushing as plant
from rechunk.recovery import pushing_passage, students
from rechunk.recovery import pushing_paths as expert
from rechunk.recovery.shooting import _endpoint_jacobian
from rechunk.recovery.transport import dynamics


def _settings(name, h):
    args = parser().parse_args(["plan", "pushing", "--maneuver", name, "--prediction", str(h)])
    return pushing.settings(design.configuration(args))


@pytest.mark.parametrize("name", ["original", "s-curve", "switch", "double-rotation"])
def test_long_contact_map(name):
    """Check the endpoint Jacobian after 32 commands in contact."""
    data = expert.data(name)
    cfg = _settings(name, 32)
    q = cfg["phases"]["contact"] + cfg["K"]
    start, block = data["x"][0, q], data["u"][0, q : q + 32]
    dyn = dynamics(plant)
    states = dyn.path(start, block)
    assert plant.contact(states).any()
    jac = _endpoint_jacobian(dyn, states, block)
    direction = np.random.default_rng(42).standard_normal(block.shape)
    direction /= np.linalg.norm(direction)
    eps = 2e-7
    right = dyn.path(start, block + eps * dyn.limit * direction)[-1]
    left = dyn.path(start, block - eps * dyn.limit * direction)[-1]
    fd = (right - left) / (2 * eps * dyn.scale)
    np.testing.assert_allclose(jac @ direction.ravel(), fd, rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize(
    "method,h,b",
    [("lift", 16, 12), ("direct", 32, 16), ("shooting", 32, 24), ("constrained", 32, 32)],
)
def test_contact_solve_and_original_suffix(method, h, b):
    cfg = dict(_settings("original", h), B=b, geometry="standard")
    data = expert.data("original")
    t, k = 17, cfg["K"]
    q = t + k
    prefix = data["u"][0, t:q] + [0.001, -0.001]
    spec = dict(id=0, time=t, condition="assisted", prefix=prefix)
    dyn = dynamics(plant)
    row = students.make_label(cfg, data, dyn, spec, method, key=1)
    pushing_jobs._check_label(row, spec, method, "standard", cfg, data)
    assert row["accepted"], row["reason"]
    path = dyn.path(data["x"][0, t], np.vstack([prefix, row["actions"]]))
    residual = (path[k + b] - data["x"][0, q + b]) / plant.STATE_SCALE
    assert np.max(np.abs(residual)) <= cfg["solver"]["endpoint_tol"]
    np.testing.assert_array_equal(row["actions"][b:], data["u"][0, q + b : q + h])
    assert dyn.distance(path[-1], data["x"][0, q + h]) <= cfg["suffix_tol"]


def test_full_passage_at_resets_and_after_crossing(tmp_path):
    data = expert.data("passage")
    x, u = data["x"][0], data["u"][0]
    gate = pushing_passage.design(x, u)
    cfg = dict(_settings("passage", 32), gate=gate)
    groups = []
    for j, q in enumerate([0, 20, 72]):
        row = dict(state=x[q], prefix=u[max(q - 4, 0) : q], type="controlled" if q else "nominal")
        groups.append((f"p{q}", q, [row]))
        np.savez(tmp_path / f"eval-{j}.npz", x=x[None, q:], u=u[None, q:], goal=data["goal"])
    pushing_paths.annotate_handoffs(groups, data, cfg)
    rows = list(pushing_paths.passage_rows(tmp_path, groups, gate))
    assert all(r["safe_final_success"] for r in rows)
    np.testing.assert_allclose([r["clearance_m"] for r in rows], 0.004, rtol=0, atol=1e-10)
    write_csv(
        tmp_path / "evaluation.csv",
        [dict(r, group=j, row=0, type=groups[j][2][0]["type"]) for j, r in enumerate(rows)],
    )
    scores = pushing_paths.passage_scores(tmp_path, groups, gate)
    assert scores["controlled"]["safe_final_success"].tolist() == [True, True]
