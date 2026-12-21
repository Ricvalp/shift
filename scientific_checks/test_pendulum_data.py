"""Small numerical and synthetic-data tests for experiment 1A."""

import numpy as np
import pytest
import torch

from rechunk.recovery import pendulum as plant
from rechunk.recovery import pendulum_learning as mlp


def _check_jac(step, jac):
    x = np.array([[0.7, -1.5], [2 * np.pi - 0.001, 1.5], [4.1, 0.0]])
    u = np.array([[1.1], [1.0], [-0.77]])
    A, B = jac(x, u)
    assert A.shape == (3, 2, 2)
    assert B.shape == (3, 2, 1)
    eps = 1e-6
    numerical = []
    for dx, du in (([1, 0], [0]), ([0, 1], [0]), ([0, 0], [1])):
        dx, du = np.asarray(dx) * eps, np.asarray(du) * eps
        numerical.append((step(x + dx, u + du) - step(x - dx, u - du)) / (2 * eps))
    np.testing.assert_allclose(
        np.concatenate((A, B), -1), np.stack(numerical, -1), atol=1e-8, rtol=1e-6
    )
    np.testing.assert_allclose(step(x, u)[0], step(x[0], u[0]), atol=2e-15)
    np.testing.assert_allclose(step(x + [2 * np.pi, 0], u), step(x, u) + [2 * np.pi, 0], atol=2e-14)
    np.testing.assert_allclose(step(x[0], u), step(np.tile(x[0], (len(u), 1)), u), atol=2e-15)


def test_discrete_tangent_and_refinement():
    _check_jac(plant.exact_step, plant.exact_jac)
    x = np.array([[0.0, 0.0], [np.pi, 0.0]])
    np.testing.assert_allclose(plant.exact_step(x, np.zeros(1)), x, rtol=0, atol=1e-15)
    u = np.array([[0.5], [-2], [0.2]])
    p = plant.refined([np.pi + 0.03, -0.5], u)
    np.testing.assert_allclose(plant.exact_step(p[:-1], u), p[1:], rtol=0, atol=1e-9)
    with pytest.raises(FloatingPointError):
        plant.exact_step([np.nan, 0], [1.0])


def test_expert_uses_wrapped_lqr_switch_and_applied_bounds():
    x = np.array([[np.pi + 0.03, 0.1], [np.pi - 0.03, -0.1], [0.1, 2.0], [4.1, -8.0]])
    u = plant.expert(x)
    np.testing.assert_allclose(u[:2, 0], [-1.3113, 1.3113], atol=1e-12)
    np.testing.assert_allclose(u[:, 0], plant.expert(x + [2 * np.pi, 0])[:, 0], atol=1e-12)
    assert u[2, 0] == plant.ACTION_LIMIT and np.max(np.abs(u)) <= plant.ACTION_LIMIT


def test_nested_split_matches_design_and_keeps_held_out_ids():
    train8, val = plant._ids(8, 3321)
    assert train8.tolist() == [22, 37, 40, 52, 61, 77, 82, 97]
    assert val.tolist() == [80, 81]
    train500, v = plant._ids(500, 3321)
    assert len(np.unique(train500)) == 500 and not set(train500) & set(v)
    for count in (8, 20, 50, 80, 500):
        train, v = plant._ids(count, 3321)
        np.testing.assert_array_equal(train, train500[:count])
        np.testing.assert_array_equal(v, val)


@pytest.mark.parametrize("noise", [0.0, 0.35, "random"])
def test_no_window_crosses_a_restart_and_train_cohorts_are_nested(noise):
    cfg = dict(plant.DEFAULTS, frames=12, random_segment=4)
    d = plant.data(cfg, 2, noise, 22)
    d2 = plant.data(cfg, 3, noise, 22)
    clean = plant.data(cfg, 2, 0, 22)
    for key in ["val_x", "val_u"]:
        np.testing.assert_array_equal(d[key], clean[key])
        np.testing.assert_array_equal(d[key], d2[key])
    for key in ["x", "u", "x_next", "valid_continuation", "train_ids"]:
        np.testing.assert_array_equal(d[key], d2[key][:2])
    np.testing.assert_array_equal(d["x_next"], plant.exact_step(d["x"][:, :-1], d["u"]))
    mask = d["valid_continuation"]
    np.testing.assert_array_equal(d["x"][:, 1:][mask], d["x_next"][mask])
    if noise == "random":
        assert np.where(~mask[0])[0].tolist() == [3, 7]
    else:
        assert mask.all()
    assert np.abs(d["u"]).max() <= plant.ACTION_LIMIT


def test_stored_starts_override_first_100_only(tmp_path):
    p = tmp_path / "starts.npy"
    x = np.random.default_rng(16).uniform([-1, -0.5], [1, 0.5], (100, 2))
    np.save(p, x)
    cfg = dict(plant.DEFAULTS, frames=3, historical_starts=p)
    d = plant.data(cfg, 2, 0, 3321)
    np.testing.assert_array_equal(d["x"][:, 0], x[d["train_ids"]])
    np.testing.assert_array_equal(d["val_x"][:, 0], x[d["val_ids"]])
    np.save(p, x[:2])
    with pytest.raises(ValueError, match="historical_starts"):
        plant.data(cfg, 2, 0, 3321)


def test_projection_tangent_and_degenerate_angle():
    net = mlp._build(dict(plant.DEFAULTS, wm_width=9), "standard", 5)
    net.y_scale.fill_(0.025)
    wm = mlp.World(net)
    _check_jac(wm.step, wm.jac)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.y_shift[1] = -1
    with pytest.raises(FloatingPointError, match="projection"):
        wm.step([0, 2], [1])


def test_auxiliary_excludes_reset_and_terminus():
    net = mlp._build(dict(plant.DEFAULTS, wm_width=3), "multistep", 8)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.y_shift[2] = 0.5
    # Training rows 0 and 1 belong to one segment. Row 2 belongs to
    # a different segment with a large velocity at its first frame.
    inputs = torch.tensor([[0.0, 1, 0, 1], [0.0, 1, 0, 0], [0.0, 1, 99.0, -1]])
    targets = torch.zeros(3, 3)
    idx = torch.arange(3)
    # Row 0 has one 2-step successor, with a velocity error of 2*0.5.
    valid = torch.tensor([True, False, False])
    loss = mlp._unrolled(net, inputs, targets, valid, idx, torch.zeros(3, 3), 5)
    assert loss.item() == pytest.approx((1 / 2) ** 2 / 3)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("kind", ["bc", "standard", "multistep", "ccil"])
def test_synthetic_training_reload_and_resume(tmp_path, kind):
    # Synthetic tensors only. These rows need not describe physical dynamics.
    # This fixture checks the fit/serialization interface with tiny networks.
    rng = np.random.default_rng(22)
    x = np.cumsum(rng.normal(scale=0.1, size=(3, 7, 2)), axis=1)
    u = rng.normal(size=(3, 6, 1))
    d = {
        "x": x[:2],
        "u": u[:2],
        "x_next": x[:2, 1:],
        "valid_continuation": np.ones((2, 6), bool),
        "val_x": x[2:],
        "val_u": u[2:],
    }
    cfg = dict(plant.DEFAULTS, wm_width=6, bc_width=6, wm_epochs=1, bc_epochs=1, batch=5, unroll=3)
    rows = []
    model = plant.fit(cfg, d, kind, 2, "cpu", tmp_path, lambda i, r: rows.append((i, r)))
    assert len(rows) == 1 and rows[0][0] == 3 and rows[0][1]["examples"] == 12
    other = plant.fit(cfg, d, kind, 2, "cpu", tmp_path, lambda *args: pytest.fail("unwanted refit"))
    if kind == "bc":
        np.testing.assert_array_equal(model(x), other(x))
    else:
        np.testing.assert_array_equal(model.step(x[:, :-1], u), other.step(x[:, :-1], u))
    with pytest.raises(ValueError, match="resume data"):
        plant.fit(cfg, d, kind, 3, "cpu", tmp_path, None)


def test_matched_updates_use_full_batches_across_epochs_and_restart(tmp_path):
    import json

    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 0.1, size=(3, 5, 2))
    u = rng.normal(size=(3, 4, 1))
    d = {
        "x": x[:2],
        "u": u[:2],
        "x_next": x[:2, 1:],
        "valid_continuation": np.ones((2, 4), bool),
        "val_x": x[2:],
        "val_u": u[2:],
    }
    # 8 training rows, batch 12, 3 updates/log interval. The fifth
    # reporting interval ends with a partially consumed training permutation.
    cfg = dict(plant.DEFAULTS, wm_width=6, wm_epochs=1, wm_updates=17, batch=12)
    base = plant.fit(cfg, d, "ccil", 7, "cpu", tmp_path / "base", None)

    def interrupt(i, metrics):
        if i == 15:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        plant.fit(cfg, d, "ccil", 7, "cpu", tmp_path / "resume", interrupt)
    resumed = plant.fit(cfg, d, "ccil", 7, "cpu", tmp_path / "resume", None)
    for k, v in base.net.state_dict().items():
        torch.testing.assert_close(v, resumed.net.state_dict()[k], rtol=0, atol=0)
    row = json.loads((tmp_path / "resume" / "fit.json").read_text())["final"]
    assert row["updates"] == 17 and row["examples"] == 17 * 12

    # A larger cohort must stop at exactly the same budget, even in the middle of a pass.
    large = {
        k: v if k.startswith("val_") else np.tile(v, (30,) + (1,) * (v.ndim - 1))
        for k, v in d.items()
    }
    plant.fit(cfg, large, "ccil", 7, "cpu", tmp_path / "large", None)
    row = json.loads((tmp_path / "large" / "fit.json").read_text())["final"]
    assert row["updates"] == 17 and row["examples"] == 17 * 12 and row["epoch"] < 1


def test_one_step_witness_exclusion_and_finite_grid_uncertainty():
    x = np.array([0.3, -0.5])
    y = plant.exact_step(x, [0.63])
    witness = plant.one_step(x, y + [2 * np.pi, 0], 1e-7, 5)
    assert witness["one_step_status"] == "witness"
    assert witness["one_step_best_action"] == pytest.approx(0.63)
    assert plant.one_step(x, y, 1e-7, 0.1)["one_step_status"] == "unresolved"
    far = plant.one_step(x, y + [0.1, 0], 0.01, 5)
    assert far["one_step_status"] == "infeasible" and far["one_step_lower_bound"] > 0.01
    interior = plant.one_step(x, plant.exact_step(x, [0.0005]), 1e-9, 5)
    assert interior["one_step_min_error"] > 1e-9 and interior["one_step_status"] == "unresolved"
    _, jac = plant.exact_jac(x, np.array([[-3.0], [1.01], [3.0]]))
    assert (
        np.max(np.linalg.norm(jac[..., 0] / plant.STATE_SCALE, axis=-1)) < far["one_step_lipschitz"]
    )
