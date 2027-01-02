"""Audit acceptance checks on invented arrays. No simulator, JAX or training."""

import json

import numpy as np
import pytest

from experiments.panda import study_audit as audit
from rechunk.io import read_json
from rechunk.recovery.telemetry import Logger


class Linear:
    """Invented integrator with non-unit state scales and one synthetic contact switch."""

    scale = np.arange(1.0, 54.0)

    def residual(self, a, b):
        return (a - b) / self.scale

    def trace(self, x, u):
        states = np.tile(x, (len(u) + 1, 1))
        states[1:, :8] += np.cumsum(u, axis=0) * self.scale[:8]
        return states, self.contacts(x, u)

    def contacts(self, x, u):
        masks = np.zeros((len(u), 4, 2), dtype=bool)
        masks[:, 0, 0] = u[:, 7] > 0
        return masks

    def saturation(self, x, u):
        # Both sets of flags refer to the same actuator at each step.
        flags = np.zeros((len(u), 2, 8), dtype=np.int8)
        flags[:, :, 7] = (u[:, 7] >= 0)[:, None]
        return flags

    def linearize(self, x, u):
        J = np.zeros((len(u) + 1, 53, u.size))
        J[-1, :8] = np.tile(np.diag(self.scale[:8]), (1, len(u)))
        return self.trace(x, u)[0], J, None


def test_audit_counts_both_regimes_and_uses_scaled_endpoint_jacobian():
    summary, rows = audit.checks(
        Linear(), "closure", 60, np.zeros(53), np.zeros((8, 8)), {"rank_rtol": 1e-6}
    )
    assert summary["rank"] == 8 and summary["nullity"] == 56
    assert summary["active_controls"] == 8
    np.testing.assert_allclose(summary["singular_values"][:8], np.sqrt(8), atol=1e-12)
    assert len(rows) == 8
    stats = audit._direction_stats(rows)
    assert stats["passed"] and stats["passing_step_sizes"] == 4
    assert stats["clipping_switches"] == stats["contact_switches"] == 4
    assert stats["max_relative_error"] < 1e-12


def test_smooth_gate_needs_two_distinct_steps_on_the_arm_direction():
    first = dict(
        case="arm",
        eta=1e-4,
        rel_error=1e-5,
        ad_norm=0.1,
        contact_switch=False,
        clipping_switch=False,
    )
    second = dict(first, eta=1e-5)
    assert audit._direction_stats([first, second])["passed"]
    for change in (
        dict(case="all"),
        dict(eta=first["eta"]),
        dict(rel_error=0.01),
        dict(ad_norm=1e-8),
        dict(contact_switch=True),
        dict(clipping_switch=True),
    ):
        assert not audit._direction_stats([first, dict(second, **change)])["passed"]
    switched = audit._direction_stats([dict(first, contact_switch=True)])
    assert not switched["passed"] and switched["max_smooth_relative_error"] is None


def test_native_mjx_contact_comparison_counts_substeps_and_fingers_separately():
    native = np.zeros((2, 4, 2), dtype=bool)
    native[0, 0] = True
    mjx = np.zeros_like(native)
    mjx[1, 2, 0] = True
    stats = audit._contact_stats(native, mjx)
    assert stats["native_bilateral_substeps"] == 1
    assert stats["mjx_contact_substeps"] == 1
    assert stats["contact_mismatch_substeps"] == 2
    assert stats["contact_mismatch_fraction"] == 2 / 8
    assert stats["left_mismatch_substeps"] == 2
    assert stats["right_mismatch_substeps"] == 1
    with pytest.raises(ValueError):
        audit._contact_stats(native, mjx[:1])


def test_contact_gates_use_phase_and_block_length():
    ranks = [
        dict(phase="lift", horizon=8, bilateral_substeps=32),
        dict(phase="lift", horizon=1, bilateral_substeps=0),
        dict(phase="closure", horizon=8, bilateral_substeps=1),
        dict(phase="approach", horizon=8, substeps_in_contact=0),
    ]
    assert all(audit._contact_gates(ranks, 8).values())
    ranks[0]["bilateral_substeps"] -= 1
    ranks[2]["bilateral_substeps"] = 0
    ranks[3]["substeps_in_contact"] = 1
    assert not any(audit._contact_gates(ranks, 8).values())


def test_replay_uses_shortest_rotation_distance_and_all_frames():
    predicted = np.zeros((3, 53))
    actual = np.zeros_like(predicted)
    predicted[1, 12] = np.pi - 0.06
    actual[1, 12] = -np.pi + 0.06
    predicted[0, 9:11] = [0.003, 0.004]
    d = audit.discrepancy(Linear(), predicted, actual)
    assert d["orientation_rad"] == pytest.approx(0.12)
    assert d["cube_m"] == pytest.approx(0.005)
    assert audit._replay_passes(dict(phase="entire", **d))
    assert not audit._replay_passes(dict(phase="closure", **d))
    for key, value in [("servo", 1e-10), ("finger_m", 0.0041), ("arm_rad", 0.0201)]:
        assert not audit._replay_passes(dict(d, phase="entire", **{key: value}))


def test_failed_gate_is_persisted_and_visible(tmp_path, capsys):
    log = Logger(tmp_path, "panda")
    result = dict(gates=dict(lift_8=True, closure_8=False), replay=[], directions=[dict(eta=1e-3)])
    audit._finish(result, tmp_path, log)
    data = read_json(tmp_path / "audit.json")
    assert data["passed"] is False
    assert data["failed_gates"] == ["closure_8"]
    assert data["directions"] == result["directions"]
    text = capsys.readouterr().out
    assert "FAILED" in text and "closure_8" in text
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert records[0]["audit/passed"] == 0 and records[0]["audit/failure_count"] == 1
    assert records[1]["gate/closure_8"] == 0 and records[1]["gate/lift_8"] == 1


def test_interior_probe_changes_only_the_finger_and_stays_inside_limits():
    dyn = Linear()
    dyn.bounds = np.tile([0.0, 0.04], (8, 1))
    u = np.zeros((8, 8))
    u[:, 0] = 0.2
    for start in [0.0, 0.04]:
        x = np.zeros(53)
        x[37] = start
        probe = audit._inside_gripper(dyn, x, u)
        np.testing.assert_array_equal(probe[:, :7], u[:, :7])
        for sign in (-1, 1):
            worst = probe[:, 7] + sign * max(audit.ETAS) / np.sqrt(8)
            targets = start + 0.04 * np.cumsum(worst)
            assert np.all((targets > 0) & (targets < 0.04))
    assert np.all(u[:, 7] == 0)
