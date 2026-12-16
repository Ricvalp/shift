"""Unwrapped joint deviations and dimensionless commands, dt² times torque.

The forward plant, inverse dynamics and embedding support a single complex
perturbation. No projections, casts to real or conjugations inside these paths.
"""

from __future__ import annotations

import numpy as np


def mass(theta, q):
    c = np.cos(theta + q[1])
    return np.array([[3 + 2 * c, 1 + c], [1 + c, 1.0]])


def quadratic(v):
    x, y = v
    return np.array([-2 * x * y - y * y, x * x])


def quadratic_jac(v):
    x, y = v
    return np.array([[-2 * y, -2 * (x + y)], [2 * x, 0.0]])


def coriolis(theta, q, v):
    return np.sin(theta + q[1]) * quadratic(v)


def step(theta, h, u):
    a, b = h[:2], h[2:4]
    impulse = u - coriolis(theta, b, b - a)
    c = 2 * b - a + np.linalg.solve(mass(theta, b), impulse)
    return np.concatenate((b, c, u))


def rollout(theta, h, commands):
    """Return all histories, including the initial and final history."""
    states = [h]
    for u in commands:
        states.append(step(theta, states[-1], u))
    return np.stack(states)


def prefix(theta, x):
    m0 = mass(theta, np.zeros(2))
    q, v = x[:2], x[2:]
    return np.stack((m0 @ (q - 2 * v), m0 @ (3 * v - q), np.zeros(2)))


def query(theta, x):
    return rollout(theta, np.zeros(6), prefix(theta, x))[-1]


def inverse(theta, a, b, c):
    return mass(theta, b) @ (c - 2 * b + a) + coriolis(theta, b, b - a)


def commands(theta, h, r):
    a, b, zero = h[:2], h[2:4], np.zeros(2)
    return np.stack(
        (
            inverse(theta, a, b, r),
            inverse(theta, b, r, zero),
            inverse(theta, r, zero, zero),
            zero,
        )
    )


def embed(theta, h, r):
    u = commands(theta, h, r)
    return np.sqrt(2.0) * np.concatenate((r, u[:3].ravel()))


def fiber_derivatives(theta, h, r, second=True):
    """Analytic R_r and optional R_rr in output-by-input order.

    u1=M(r)(b-2r)+sin(theta+r[1])Q(r-b), u2=M(0)r+sin(theta)Q(r).
    The last term of u2 contributes to both first and second derivatives.
    """
    b = h[2:4]
    d, v = b - 2 * r, r - b
    c, s = np.cos(theta + r[1]), np.sin(theta + r[1])
    s0 = np.sin(theta)
    coeff = np.array([[2.0, 1.0], [1.0, 0.0]])
    m_prime = -s * coeff
    e = np.array([0.0, 1.0])
    dq = quadratic_jac(v)
    j1 = -2 * mass(theta, r) + s * dq + np.outer(m_prime @ d + c * quadratic(v), e)
    j2 = mass(theta, np.zeros(2)) + s0 * quadratic_jac(r)
    jac = np.sqrt(2.0) * np.vstack((np.eye(2), mass(theta, b), j1, j2))
    if not second:
        return jac
    hq = np.array([[[0.0, -2.0], [-2.0, -2.0]], [[2.0, 0.0], [0.0, 0.0]]])
    mixed = (-2 * m_prime + c * dq)[:, :, None] * e
    pure = -c * (coeff @ d) - s * quadratic(v)
    h1 = s * hq + mixed + mixed.transpose(0, 2, 1) + pure[:, None, None] * np.outer(e, e)
    hess = np.sqrt(2.0) * np.concatenate((np.zeros((4, 2, 2)), h1, s0 * hq))
    return jac, hess


def complex_jacobian(fun, x):
    """Complex step on a holomorphic first-derivative path, never nested."""
    step_size = 1e-25
    return np.stack(
        [
            fun(x + (1j * step_size) * e).imag / step_size
            for e in np.eye(x.size).reshape((x.size,) + x.shape)
        ],
        axis=-1,
    )


def horizontal(theta, x, r, dx):
    """Reduced connection applied to a prefix-chart tangent dx."""
    eta = 1e-25
    # Keep the real primal separate. Complex-valued linear solves can take
    # different pivot paths, even when the infinitesimal is many orders smaller.
    j = fiber_derivatives(theta, query(theta, x), r, second=False)
    k_dx = embed(theta, query(theta, x + (1j * eta) * dx), r).imag / eta
    # Equivalent to -(JᵀJ)⁻¹JᵀK dx. The two columns are always independent
    # because the embedding includes sqrt(2)*r. QR avoids squaring their
    # condition number in this small-signal transport calculation.
    q, upper = np.linalg.qr(j, mode="reduced")
    return -np.linalg.solve(upper, q.T @ k_dx)


def linear_r(theta, h):
    m0 = mass(theta, np.zeros(2))
    m2 = m0 @ m0
    return np.linalg.solve(np.eye(2) + 6 * m2, m2 @ (4 * h[2:4] - h[:2]))


def diagnostics(theta, h, r, rank_rtol):
    """Replay the nonlinear correction and differentiate the *forward* endpoint."""
    u = commands(theta, h, r)
    histories = rollout(theta, h, u)
    d = complex_jacobian(lambda v: rollout(theta, h, v)[-1], u)
    spectrum = np.linalg.svd(d, compute_uv=False)
    rank = int(np.sum(spectrum > rank_rtol * spectrum[0]))
    return dict(
        endpoint=histories[-1],
        endpoint_inf=np.linalg.norm(histories[-1], ord=np.inf),
        rank=rank,
        nullity=u.size - rank,
        singular_values=spectrum,
        q1_error=histories[1, 2:4] - r,
        q2=histories[2, 2:4],
    )
