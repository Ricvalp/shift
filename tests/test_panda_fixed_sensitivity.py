"""Initial equation diagnostics on invented linear systems, without simulators."""

import json

import numpy as np
import pytest

from experiments.panda.fixed_sensitivity import GROUPS, diagnose
from experiments.panda.study_teacher import defaults, solve_fixed
from rechunk.geometry.linear import Factor
from rechunk.geometry.options import Options
from rechunk.recovery.transport import BoundedSystem


class Coupled:
    """The first joint affects warm start one step later, the finger immediately."""

    limit = 1.0

    def __init__(self):
        self.scale = np.ones(53)
        self.scale[52] = 0.125
        self.A = np.eye(53)
        self.A[52, 0] = 1.0
        self.B = np.eye(53, 8)
        self.B[7, 7] = 0.0
        self.B[52, 7] = 1.0

    def path(self, x, u):
        states = [x]
        for cmd in u:
            states.append(self.A @ states[-1] + self.B @ cmd)
        return np.stack(states)

    def jac(self, states, u):
        return np.tile(self.A, (len(u), 1, 1)), np.tile(self.B, (len(u), 1, 1))


def problem():
    p0 = np.zeros((1, 8))
    p0[:, 7] = -0.3
    p1 = p0.copy()
    p1[0, 0] = 0.5
    u = np.zeros((1, 8))
    u[0, 7] = 0.1
    return np.zeros(53), p0, p1, u


def test_fixed_loss_of_compatibility_is_attributed_to_scaled_warm_start():
    dyn = Coupled()
    opts = dict(compatibility_tol=2e-8)
    original = diagnose(dyn, *problem(), opts, fixed=False)
    assert original["rank"] == 8 and original["reason"] == "ok"
    assert original["linear_residual"] < 1e-14
    fixed = diagnose(dyn, *problem(), opts)
    assert fixed["rank"] == 7 and fixed["reason"] == "incompatible"
    assert fixed["linear_residual"] == 4.0
    assert fixed["compatibility_threshold"] == 8e-8
    assert fixed["residual_ratio"] == pytest.approx(5e7)
    assert fixed["worst_group"] == "cube_angular_warmstart" and fixed["worst_index"] == 52
    assert fixed["group_residuals"]["cube_angular_warmstart"] == 4.0
    settings = defaults()
    settings["solver"].update(opts)
    rejected = solve_fixed(dyn, *problem(), "lift", 0, settings)
    assert not rejected.ok and rejected.reason == fixed["reason"]
    assert rejected.diagnostics["detail"]["linear_residual"] == fixed["linear_residual"]
    np.testing.assert_array_equal(fixed["linear_components"], np.r_[np.zeros(52), 4.0])
    assert [i for group in GROUPS.values() for i in np.arange(53)[group]] == list(range(53))
    json.dumps([original, fixed], allow_nan=False)


def test_fixed_spectrum_uses_rollout_metric_and_full_state_coupling():
    dyn = Coupled()
    x, p0, p1, u = problem()
    expert = np.vstack([u, -u, u])
    # Compute in all eight coordinates and restrict the full quadratic form
    # independently from the seven-channel adapter used in the diagnostic.
    anchor = dyn.path(x, p0)[-1]
    query = dyn.path(x, p1)[-1]
    system = BoundedSystem(dyn, anchor, query, expert, None, "lift", Options(), source=(x, p0, p1))
    h, dx = system.prefix(0.0, tangent=True)
    z = system.linearize(h, expert, dx)
    cols = np.arange(expert.size) % 8 != 7
    factor = Factor(z.M[cols][:, cols], z.D[:, cols])
    expected = factor.solve(-z.dh_end, z.mixed[cols])
    actual = diagnose(dyn, x, p0, p1, expert, {})
    assert actual["reason"] == "ok" and actual["rank"] == factor.rank
    assert actual["nullity"] == 21 - factor.rank
    np.testing.assert_allclose(actual["spectrum"], factor.s, atol=1e-12)
    np.testing.assert_allclose(
        actual["linear_components"], factor.D @ expected.velocity + z.dh_end, atol=1e-12
    )


def test_unstable_rank_is_reported_without_claiming_a_residual():
    dyn = Coupled()
    dyn.B[6, 6] = 1e-6
    row = diagnose(dyn, *problem(), {})
    assert row["reason"] == "unstable_rank"
    assert row["rank_cutoff"] == pytest.approx(1e-6)
    assert row["spectrum"][-1] == pytest.approx(row["rank_cutoff"])
    assert row["linear_residual"] is None and row["worst_group"] is None
    json.dumps(row, allow_nan=False)


def test_changed_finger_is_allowed_only_for_original_prefix():
    dyn = Coupled()
    x, p0, p1, u = problem()
    p1[0, 7] = 0.0
    with pytest.raises(ValueError, match="finger"):
        diagnose(dyn, x, p0, p1, u, {})
    assert diagnose(dyn, x, p0, p1, u, {}, fixed=False)["reason"] == "ok"
