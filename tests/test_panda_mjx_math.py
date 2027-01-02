"""Pure rotation chart checks, independent of the optional simulator or JAX."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from experiments.panda.mjx_backend import _check, _exp, _log, _product


@pytest.mark.parametrize("theta", [0.0, 1e-14, 1e-8, 1e-4, 0.6, np.pi - 1e-4])
def test_local_chart_round_trip_and_sign(theta):
    # A non-identity reference catches left/right multiplication errors.
    origin = Rotation.from_rotvec([0.3, 0.2, -0.5])
    ref = origin.as_quat(scalar_first=True)
    v = theta * np.array([3.0, -4.0, 0.0]) / 5
    quaternion = _product(ref, _exp(v, np), np)
    expected = (origin * Rotation.from_rotvec(v)).as_quat(scalar_first=True)
    np.testing.assert_allclose(quaternion, expected, atol=1e-15, rtol=0)
    inv = ref * [1, -1, -1, -1]
    for sign in (-1, 1):
        local = _log(_product(inv, sign * quaternion, np), np)
        np.testing.assert_allclose(local, v, atol=1e-15, rtol=0)


def test_cut_and_nonfinite_state_are_rejected():
    states = np.zeros((2, 53))
    states[1, 12] = np.pi
    with pytest.raises(FloatingPointError, match="chart"):
        _check(states)
    states[1, 12] = np.nan
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        _check(states)
    states[:, 12] = [np.pi - 0.01, -np.pi + 0.01]
    with pytest.raises(FloatingPointError, match="crossed"):
        _check(states)
