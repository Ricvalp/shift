"""Algebra and protocol fixtures only. No simulator, solver or training steps."""

from types import SimpleNamespace

import numpy as np
import pytest

from rechunk.recovery.transport import MarkovSystem, pushing_state_weights


@pytest.mark.parametrize("b", [8, 16])
def test_geometry_definitions(b):
    assert pushing_state_weights("standard", b, 4) is None
    expected = np.ones((b, 8))
    expected[:, 2:5] = [25.0, 25.0, (1 / 0.15) ** 2]
    np.testing.assert_allclose(pushing_state_weights("pose", b, 4), expected)

    rotation = np.ones((b, 8))
    rotation[:, [4, 7]] = 4
    np.testing.assert_array_equal(pushing_state_weights("rotation", b, 4), rotation)

    replan = np.ones((b, 8))
    replan[4] = 4
    np.testing.assert_array_equal(pushing_state_weights("replan", b, 4), replan)


@pytest.mark.parametrize("name,k", [("missing", 4), ("replan", 0), ("replan", 8)])
def test_invalid_geometry(name, k):
    with pytest.raises(ValueError):
        pushing_state_weights(name, 8, k)


def _fixture(weights):
    # Preset values and arbitrary matrix blocks. No transition function.
    states = np.arange(8.0).reshape(4, 2)
    a = np.broadcast_to(np.array([[1.0, 0.25], [0.0, 1.0]]), (3, 2, 2))
    b = np.broadcast_to(np.array([[2.0], [1.0]]), (3, 2, 1))
    dyn = SimpleNamespace(
        scale=np.array([0.5, 2.0]),
        limit=3.0,
        path=lambda x, u: states,
        jac=lambda x, u: (a, b),
    )
    return MarkovSystem(
        dyn, states[0], states[0], np.ones((3, 1)), None, "lift", None, state_weights=weights
    )


@pytest.mark.parametrize("weights", [np.ones((4, 2)), np.zeros((3, 2)), np.full((3, 2), np.nan)])
def test_invalid_state_diagonal(weights):
    with pytest.raises(ValueError, match="weights"):
        _fixture(weights)


def test_row_scaling_applies_to_both_derivatives_and_never_to_endpoint_or_actions():
    weights = np.array([[4.0, 1], [1, 16], [9, 4]])
    scale = np.c_[np.sqrt(weights), np.ones(3)].ravel()
    plain, weighted = _fixture(None), _fixture(weights)
    h, dh = plain.prefix(0.0), np.array([0.25, 1.0])
    ref = plain.linearize(h, plain.expert, dh)
    z = weighted.linearize(h, weighted.expert, dh)

    np.testing.assert_array_equal(weighted.target, plain.target)
    for key in ("end", "D", "dh_end"):
        np.testing.assert_array_equal(getattr(z, key), getattr(ref, key))
    np.testing.assert_allclose(z.psi, scale * ref.psi)
    np.testing.assert_array_equal(z.psi, weighted.anchor)
    np.testing.assert_allclose(z.J, scale[:, None] * ref.J)
    np.testing.assert_allclose(z.dh_psi, scale * ref.dh_psi)
    np.testing.assert_allclose(z.M, ref.J.T @ (scale[:, None] ** 2 * ref.J))
    np.testing.assert_allclose(z.mixed, ref.J.T @ (scale**2 * ref.dh_psi))
