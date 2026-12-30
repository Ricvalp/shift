"""User-run checks on the planar pushing plant and frozen model derivatives."""

import numpy as np
import pytest

from rechunk.recovery import pushing
from rechunk.recovery.shooting import _endpoint_jacobian, shoot
from rechunk.recovery.transport import dynamics


@pytest.mark.parametrize("kind", ["exact", "standard", "multistep"])
def test_contact_block_and_normalized_endpoint_derivative(kind):
    exact = dynamics(pushing)
    if kind == "exact":
        dyn = exact
    else:
        import torch

        from rechunk.recovery.pushing_learning import FrozenModel, PushingNet

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            dyn = dynamics(pushing, FrozenModel(PushingNet(kind, 16)))

    start, commands = pushing._reference()
    reference = exact.path(start, commands)
    contact = int(np.flatnonzero(pushing.contact(reference))[0])
    query = reference[contact]
    block = commands[contact : contact + 8]
    states = dyn.path(query, block)
    jac = _endpoint_jacobian(dyn, states, block)
    direction = np.random.default_rng(42).standard_normal(block.shape)
    direction /= np.linalg.norm(direction)
    eps = 2e-7
    plus = dyn.path(query, block + eps * dyn.limit * direction)[-1]
    minus = dyn.path(query, block - eps * dyn.limit * direction)[-1]
    fd = (plus - minus) / (2 * eps * dyn.scale)
    np.testing.assert_allclose(jac @ direction.ravel(), fd, rtol=2e-4, atol=2e-6)

    result = shoot(dyn, query, states[-1], block, key=1, restarts=3, lm_steps=10, endpoint_tol=1e-6)
    assert result.ok and result.diagnostics["iterations"] == 0
    np.testing.assert_array_equal(result.u, block)


def test_recover_after_perturbed_prefix_in_free_motion():
    dyn = dynamics(pushing)
    start, commands = pushing._reference()
    start[0] = -1.0  # Isolate a reachable rank-two endpoint from contact dynamics.
    prefix, block = commands[:4], commands[4:12]
    anchor = dyn.path(start, prefix)[-1]
    query = dyn.path(start, prefix + np.array([0.03, -0.02]))[-1]
    target = dyn.path(anchor, block)[-1]
    assert dyn.distance(dyn.path(query, block)[-1], target) > 0.01
    tol = 1e-6
    result = shoot(dyn, query, target, block, key=1, restarts=3, lm_steps=10, endpoint_tol=tol)
    assert result.ok, result.diagnostics
    assert result.diagnostics["selected_restart"] == 0
    assert result.u.shape == block.shape and np.abs(result.u).max() <= dyn.limit
    achieved = dyn.path(query, result.u)[-1]
    error = np.max(np.abs(achieved / dyn.scale - target / dyn.scale))
    assert error <= tol
    assert result.diagnostics["endpoint_error"] == pytest.approx(error, abs=1e-14)


def test_common_gate_and_unchanged_suffix():
    from rechunk.recovery.students import make_label

    dyn = dynamics(pushing)
    start, u = pushing._reference()
    start[0] = -1.0
    data = {"x": dyn.path(start, u)[None], "u": u[None]}
    cfg = dict(
        K=4, B=8, H=16, solver=dict(endpoint_tol=1e-6), suffix_tol=1e-3, restarts=3, lm_steps=10
    )
    # Both position components are within tolerance even though the L2 norm exceeds it.
    tiny = 0.9e-6 * pushing.STATE_SCALE[:2] / (4 * pushing.DT)
    spec = dict(time=0, id=1, condition="assisted", prefix=u[:4] + tiny)
    for method in ("direct", "fixed", "lift", "shooting"):
        label = make_label(cfg, data, dyn, spec, method, key=1)
        assert label["predicted_miss"] > 1e-6 and label["reason"] == "no_drift"
        assert label["cost"]["model_calls"] == 0
    spec["prefix"] = u[:4] + [0.03, -0.02]
    label = make_label(cfg, data, dyn, spec, "shooting", key=1)
    assert label["accepted"] and label["endpoint_error"] <= 1e-6
    assert label["actions"].shape == (16, 2)
    np.testing.assert_array_equal(label["actions"][8:], u[12:20])
    for cost in ("model_calls", "derivative_calls"):
        assert label["cost"][cost] == label["diagnostics"][cost] > 0


def test_reuse_end_to_end_and_resume(tmp_path):
    """User-run tiny dataset, real fits, corrections, motion and receipt validation."""
    import csv

    from rechunk.__main__ import parser
    from rechunk.io import read_json, sha256, write_json

    src, dest = tmp_path / "baseline", tmp_path / "shooting"
    config = tmp_path / "tiny.json"
    write_json(
        config,
        dict(
            kinds=["standard"],
            wm_steps=1,
            wm_width=12,
            wm_batch=4,
            wm_episodes=3,
            val_episodes=1,
            wm_horizon=3,
            validation_windows=2,
            base_steps=1,
            post_steps=1,
            policy_width=16,
            policy_blocks=1,
            policy_batch=4,
            heun=1,
            train_times=[4],
            draws=1,
            phases={"approach": 6},
            repeats=1,
            offsets=[0, 0.03],
            solver=dict(max_steps=4, max_retries=2),
        ),
    )

    def execute(root, *flags):
        a = parser().parse_args(
            [
                "recovery",
                "pushing",
                "--config",
                str(config),
                "--out",
                str(root),
                "--wandb",
                "disabled",
                *flags,
            ]
        )
        a.func(a)

    def rows(name):
        with (dest / name).open() as f:
            return list(csv.DictReader(f))

    execute(src)
    frozen = {f: sha256(f) for f in src.rglob("*") if f.is_file()}
    flags = ["--shooting", "--reuse-from", str(src), "--resume"]
    execute(dest, *flags)
    completed = {f: sha256(f) for f in dest.glob("*/DONE.json")}
    execute(dest, *flags)
    assert len(completed) == 3 and all(sha256(f) == digest for f, digest in completed.items())
    assert frozen == {f: sha256(f) for f in src.rglob("*") if f.is_file()}
    assert read_json(dest / "progress.json")["pending"] == []
    for path in [
        "base/policy.pt",
        "base/data.npz",
        "base/proposals.json",
        "base/handoffs.json",
        "standard/model.pt",
    ]:
        assert sha256(dest / path) == sha256(src / path)
    assert len(rows("policy.csv")) == 2 * 12
    assert len(rows("policy-comparison.csv")) == 2 * 2 * 3
    assert len(rows("teacher-comparison.csv")) == 2 * 2 * 3
    for cell in ("exact", "standard"):
        candidates = rows(f"{cell}/physical.csv")
        assert len(candidates) == 2 * 4
        selected = {r["id"] for r in rows(f"{cell}/restarts.csv") if r["selected"] == "True"}
        accepted = {
            r["id"] for r in candidates if r["method"] == "shooting" and r["accepted"] == "True"
        }
        assert accepted <= selected
        assert (dest / cell / "motion/shooting-all-0.npz").exists()
        assert (dest / cell / "motion/shooting-matched-0.gif").exists()
        a, b = [
            read_json(dest / cell / "students" / name / "cohort.json")
            for name in ("matched-patch", "matched-shooting")
        ]
        assert a["ids"] == b["ids"] and a["fallback"] == b["fallback"]
