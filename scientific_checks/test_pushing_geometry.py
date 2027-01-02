"""User-run contact derivative checks and B=H corrections for Experiment 1B."""

import numpy as np
import pytest

from rechunk.geometry.options import Options
from rechunk.recovery import pushing
from rechunk.recovery.students import make_label
from rechunk.recovery.transport import MarkovSystem, dynamics, pushing_state_weights


@pytest.mark.parametrize("geometry", ["standard", "pose", "rotation", "replan"])
@pytest.mark.parametrize("b", [8, 16])
def test_contact_mixed_term_and_direct_gradient(geometry, b):
    dyn = dynamics(pushing)
    x, u = pushing._reference()
    x = dyn.path(x, u[:24])[-1]
    p0 = u[24:28]
    p1 = p0 + np.array([0.005, -0.007])
    block = u[28 : 28 + b]
    system = MarkovSystem(
        dyn,
        dyn.path(x, p0)[-1],
        dyn.path(x, p1)[-1],
        block,
        None,
        "lift",
        Options(),
        source=(x, p0, p1),
        state_weights=pushing_state_weights(geometry, b, 4),
    )
    s = 0.4
    h, dh = system.prefix(s, tangent=True)
    v = system.expert
    z = system.linearize(h, v, dh)
    np.testing.assert_array_equal(z.psi, system.values(h, v)[0])
    eps = 2e-7
    plus, minus = [system.values(system.prefix(s + sign * eps), v) for sign in [1, -1]]
    ds = (plus[0] - minus[0]) / (2 * eps)
    np.testing.assert_allclose(z.dh_psi, ds, rtol=2e-4, atol=2e-6)
    np.testing.assert_allclose(z.dh_end, (plus[1] - minus[1]) / (2 * eps), rtol=2e-4, atol=2e-6)

    direction = np.random.default_rng(42).standard_normal(v.shape)
    direction /= np.linalg.norm(direction)
    plus, minus = [system.values(h, v + sign * eps * direction) for sign in [1, -1]]
    du = (plus[0] - minus[0]) / (2 * eps)
    np.testing.assert_allclose(z.J @ direction.ravel(), du, rtol=2e-4, atol=2e-6)
    np.testing.assert_allclose(
        z.D @ direction.ravel(), (plus[1] - minus[1]) / (2 * eps), rtol=2e-4, atol=2e-6
    )
    assert direction.ravel() @ z.mixed == pytest.approx(du @ ds, rel=2e-4, abs=2e-6)
    gradient = z.J.T @ (z.psi - system.anchor)
    costs = [0.5 * np.sum((y[0] - system.anchor) ** 2) for y in (plus, minus)]
    assert gradient @ direction.ravel() == pytest.approx(
        (costs[0] - costs[1]) / (2 * eps), rel=2e-4, abs=2e-6
    )


@pytest.mark.parametrize("geometry", ["standard", "pose", "rotation", "replan"])
@pytest.mark.parametrize("method", ["lift", "direct"])
def test_full_length_free_motion_label_without_suffix(geometry, method):
    dyn = dynamics(pushing)
    start, commands = pushing._reference()
    start[0] = -1.0
    commands = commands[:20]
    states = dyn.path(start, commands)
    data = {"x": states[None], "u": commands[None]}
    cfg = {"K": 4, "B": 16, "H": 16, "geometry": geometry, "solver": {"endpoint_tol": 1e-6}}
    spec = {"time": 0, "id": 1, "condition": "assisted", "prefix": commands[:4] + [0.03, -0.02]}
    label = make_label(cfg, data, dyn, spec, method, key=1)
    assert label["accepted"], label
    assert label["geometry"] == geometry and label["suffix_numerical_error"] is None
    assert label["actions"].shape == (16, 2)
    assert np.max(abs(label["actions"])) <= dyn.limit
    reached = dyn.path(label["query"], label["actions"])[-1]
    np.testing.assert_allclose(reached / dyn.scale, states[-1] / dyn.scale, atol=1e-6, rtol=0)


@pytest.mark.parametrize("method", ["lift", "shooting"])
@pytest.mark.parametrize("b", [8, 16])
def test_intermediate_window_replays_the_corrected_prefix(method, b):
    """User-run independent replay from a displaced free-motion start."""
    from experiments.peano.pushing_jobs import _two_windows

    dyn = dynamics(pushing)
    start, commands = pushing._reference()
    start[0] = -1.0
    commands = commands[:24]
    states = dyn.path(start, commands)
    data = {"x": states[None], "u": commands[None]}
    cfg = {
        "K": 4,
        "B": b,
        "H": 16,
        "geometry": "standard",
        "intermediate": True,
        "restarts": 8,
        "lm_steps": 50,
        "suffix_tol": 1e-3,
        "solver": {"endpoint_tol": 1e-6},
    }
    spec = {"time": 0, "id": 1, "condition": "assisted", "prefix": commands[:4] + [0.03, -0.02]}
    label = make_label(cfg, data, dyn, spec, method, key=1)
    assert label["accepted"], label
    x, u = _two_windows(cfg, data, [label], "intermediate")
    trajectory = dyn.path(start, np.vstack((spec["prefix"], u[0])))
    np.testing.assert_array_equal(x, trajectory[[4, 8]])
    assert not np.array_equal(x[1], states[8])
    np.testing.assert_array_equal(u[1, : b - 4], u[0, 4:b])
    np.testing.assert_array_equal(u[1, b - 4 :], commands[4 + b : 24])
    continuation = dyn.path(x[1], u[1])
    np.testing.assert_array_equal(continuation[:13], trajectory[8:21])
    assert dyn.distance(continuation[-1], states[24]) <= cfg["suffix_tol"]
