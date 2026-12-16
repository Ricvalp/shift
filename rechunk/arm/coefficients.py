"""Anchor-only Taylor calculation, independent of all measurement solvers.

The symbol R denotes the reduced embedding. Its mixed derivatives here require
only the *linear* prefix response because all terms differentiate in r at least
once. Neither a finite epsilon nor a computed teacher enters this module.
"""

from __future__ import annotations

from itertools import product

import numpy as np


def distribution(beta):
    mean = np.array([beta, beta, 0.0, 0.0])
    signs = np.asarray(list(product((-1.0, 1.0), repeat=4)))
    return signs + mean, mean


def anchor(theta):
    # Taylor-expand the inverse dynamics separately from mechanics.py.
    c, s = np.cos(theta), np.sin(theta)
    m = np.array([[3 + 2 * c, 1 + c], [1 + c, 1.0]])
    m1 = -s * np.array([[2.0, 1.0], [1.0, 0.0]])
    ia, iv = np.eye(4)[:2], np.eye(4)[2:]
    da, db = ia - iv, ia
    j = np.sqrt(2.0) * np.vstack((np.eye(2), m, -2 * m, m))
    k = np.sqrt(2.0) * np.vstack((np.zeros((2, 4)), m @ (da - 2 * db), m @ db, np.zeros((2, 4))))
    g = j.T @ j
    linear = -np.linalg.solve(g, j.T @ k)
    horizontal = k + j @ linear

    def dv(v):
        # Gradient of the quadratic velocity term including sin(theta).
        x, y = v
        return 2 * s * np.array([[-y, -x - y], [x, 0.0]])

    def d_jac(b, r):
        # Terms of degree one in the expansion of R_r.
        u0 = b[1] * m1
        u1 = -2 * r[1] * m1 + np.outer(m1 @ (b - 2 * r), [0.0, 1.0]) + dv(r - b)
        u2 = dv(r)
        return np.sqrt(2.0) * np.vstack((np.zeros((2, 2)), u0, u1, u2))

    derivative = np.stack([d_jac(b, r) for b, r in zip(db.T, linear.T)])
    # A axes = (differentiation direction i, horizontal direction j, r).
    a = np.stack([np.linalg.solve(g, d.T @ horizontal).T for d in derivative])
    symmetric = a + a.swapaxes(0, 1)
    omega = a.swapaxes(0, 1) - a
    np.testing.assert_allclose(g, 2 * (np.eye(2) + 6 * m @ m), rtol=2e-15, atol=1e-14)
    np.testing.assert_allclose(j.T @ horizontal, 0.0, atol=2e-13)
    np.testing.assert_array_equal(symmetric, symmetric.swapaxes(0, 1))
    np.testing.assert_array_equal(omega, -omega.swapaxes(0, 1))
    return dict(
        J=j,
        K_x=k,
        G_0=g,
        L_0=linear,
        horizontal=horizontal,
        D=derivative,
        A=a,
        S=symmetric,
        Omega=omega,
    )


def predict(tensors, beta):
    """Exact expectations on the unscaled product distribution."""
    x, mean = distribution(beta)
    g, sym, omega = (tensors[key] for key in ("G_0", "S", "Omega"))

    def form(tensor, a, b):
        return np.einsum("...i,ijk,...j->...k", a, tensor, b)

    def energy(values):
        return np.mean(np.einsum("...i,ij,...j->...", values, g, values))

    def variance(values):
        return energy(values - values.mean(axis=0))

    diff = x[None, :, :] - x[:, None, :]
    ac = form(omega, x[:, None, :] - mean, x[None, :, :] - mean) / 2
    vertical = form(sym, diff, diff) / 4
    bias = form(omega, mean, x) / 2
    star = energy(ac) + energy(vertical)
    return dict(
        curvature=energy(ac),
        vertical=energy(vertical),
        mean=star,
        straight=star + 2 * variance(bias),
        direct=star + 2 * variance(-form(sym, x, x) / 4 - bias),
    )


def waypoint_limit(limits, waypoint):
    return limits["mean"] + (limits["straight"] - limits["mean"]) * (waypoint - 1) ** 2
