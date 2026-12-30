"""E3. Discrete second-order forward AD and differentiated horizontal KKT.

Controls are physical throughout. Initial and terminal state coordinates and
each state in the embedding are scaled. Box constraints are absent ONLY for
evaluating the smooth differential geometry and the unbounded fresh diagnostic.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

from rechunk.geometry.linear import Failure, checked, inf
from rechunk.recovery import pendulum as plant

from .local_fixture import finite_qp

SCALE = plant.STATE_SCALE


@dataclass
class Jet:
    value: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def __add__(self, other):
        return Jet(self.value + other.value, self.first + other.first, self.second + other.second)

    def __mul__(self, weight):
        return Jet(self.value * weight, self.first * weight, self.second * weight)

    def sin(self):
        y = np.sin(self.value)
        c = np.cos(self.value)
        return Jet(
            y,
            c[..., None] * self.first,
            c[..., None, None] * self.second
            - y[..., None, None] * self.first[..., None, :] * self.first[..., None],
        )


def step_hessians(states, controls):
    """Hessians of a held step w.r.t. physical (q,w,u). Shape (...,2,3,3)."""
    q, w, u = (
        Jet(v, np.broadcast_to(i, v.shape + (3,)), np.zeros(v.shape + (3, 3)))
        for v, i in zip((states[..., 0], states[..., 1], controls), np.eye(3), strict=True)
    )
    h = plant.DT / 2
    for _ in range(2):
        a, b = w, u + q.sin() * (-plant.G)
        c, d = w + b * (h / 2), u + (q + a * (h / 2)).sin() * (-plant.G)
        f, g = w + d * (h / 2), u + (q + c * (h / 2)).sin() * (-plant.G)
        j, k = w + g * h, u + (q + f * h).sin() * (-plant.G)
        q = q + (a + c * 2 + f * 2 + j) * (h / 6)
        w = w + (b + d * 2 + g * 2 + k) * (h / 6)
    return np.stack([q.second, w.second], axis=-3)


@dataclass
class Tape:
    path: np.ndarray
    U: np.ndarray
    A: np.ndarray
    Z: np.ndarray
    psi: np.ndarray
    end: np.ndarray
    embedding: np.ndarray
    endpoint: np.ndarray

    def second(self):
        """One anchor. Propagate both Hessians through all B transitions."""
        if len(self.U) != 1:
            raise ValueError("Second derivative panel expects one window")
        B = self.U.shape[1]
        local = step_hessians(self.path[0, :-1], self.U[0])
        h = np.zeros((2, B + 2, B + 2))
        H = np.zeros((B, 3, B + 2, B + 2))
        for t in range(B):
            H[t, :2] = h / SCALE[:, None, None]
            Z = self.Z[0, t]
            h = np.einsum("ij,jkl->ikl", self.A[0, t], h) + Z.T @ local[t] @ Z
        return H.reshape(-1, B + 2, B + 2) / np.sqrt(B), h / SCALE[:, None, None]

    def curvature(self, residual, dual):
        """Exact non-Gauss-Newton part of the Lagrangian Hessian via discrete adjoints."""
        n, B = self.U.shape
        local = step_hessians(self.path[:, :-1], self.U)
        slopes = residual.reshape(n, B, 3)[:, :, :2] / (np.sqrt(B) * SCALE)
        adjoint = np.empty((n, B, 2))
        adjoint[:, -1] = dual / SCALE
        for t in range(B - 1, 0, -1):
            adjoint[:, t - 1] = slopes[:, t] + np.einsum("nij,ni->nj", self.A[:, t], adjoint[:, t])
        h = np.einsum("ntijk,nti->ntjk", local, adjoint)
        Z = self.Z[..., 2:]
        return Z.reshape(n, -1, B).transpose(0, 2, 1) @ (h @ Z).reshape(n, -1, B)


def tape(x, U, calls=None):
    """Batched directional derivatives. Inputs (N,2) and (N,B), both physical."""
    n, B = U.shape
    if calls is not None:
        calls["rollouts"] += n
        calls["step_derivatives"] += B * n
    path = np.empty((n, B + 1, 2))
    A = np.empty((n, B, 2, 2))
    Z = np.zeros((n, B, 3, B + 2))
    Z[:, :, 2, 2:] = np.eye(B)
    path[:, 0] = x
    tangent = np.zeros((n, 2, B + 2))
    tangent[:, :, :2] = np.diag(SCALE)
    for t in range(B):
        # Use the same two held-action stages as the physical replay.
        Y = plant._advance(path[:, t], U[:, t, None], True)
        path[:, t + 1] = Y[..., 0]
        A[:, t] = Y[..., 1:3]
        Z[:, t, :2] = tangent
        tangent = Y[..., 1:] @ Z[:, t]
    block_scale = np.r_[SCALE, 3.0] * np.sqrt(B)
    psi = np.concatenate((path[:, :-1], U[..., None]), axis=2) / block_scale
    return Tape(
        path,
        U,
        A,
        Z,
        checked(psi.reshape(n, -1)),
        path[:, -1] / SCALE,
        (Z / block_scale[:, None]).reshape(n, -1, B + 2),
        checked(tangent / SCALE[:, None]),
    )


def kkt(M, J):
    *prefix, r, n = J.shape
    out = np.zeros((*prefix, n + r, n + r))
    out[..., :n, :n] = M
    out[..., n:, :n] = J
    out[..., :n, n:] = J.swapaxes(-1, -2)
    return out


def _horizontal(t):
    F, J = t.embedding, t.endpoint
    G = F.swapaxes(-1, -2) @ F
    K = kkt(G[:, 2:, 2:], J[:, :, 2:])
    rhs = -np.concatenate((G[:, 2:, :2], J[:, :, :2]), axis=1)
    solution = checked(np.linalg.solve(K, rhs))
    if inf(K @ solution - rhs) > 1e-8 * max(1.0, inf(rhs)):
        raise Failure("differentiation_kkt_residual")
    L = solution[:, :-2]
    H = np.concatenate((np.broadcast_to(np.eye(2), (len(J), 2, 2)), L), axis=1)
    P = (F @ H).swapaxes(-1, -2) @ (F @ H)
    return K, solution, H, P


def _differences(q, u, T, nominal, h, calls):
    # Repair every sign and basis element independently, without clipping.
    scales = h / np.maximum(np.linalg.norm(T, axis=0), 1.0)
    a = T.T * scales[:, None]
    shifts = np.vstack((a, -a))
    x = q + shifts[:, :2] * SCALE
    V = u + shifts[:, 2:]
    for _ in range(6):
        t = tape(x, V, calls)
        r = nominal - t.end
        if inf(r) < 3e-14:
            break
        J = t.endpoint[:, :, 2:]
        V = V + np.array([np.linalg.lstsq(D, d, rcond=None)[0] for D, d in zip(J, r, strict=True)])
    else:
        raise Failure("fd_fiber_repair", residual=inf(r))
    _, _, H, P = _horizontal(t)
    m = T.shape[1]
    dL = (H[:2, 2:] - H[m : m + 2, 2:]) / (2 * scales[:2, None, None])
    dP = (P[2:m] - P[m + 2 :]) / (2 * scales[2:, None, None])
    return dL[0, :, 1] - dL[1, :, 0], dP


def directions(n, mean):
    # Fixed phase distinct from all random design directions. Nested upon doubling.
    a = 0.317 + np.arange(n) * (2 * np.pi / n)
    return np.asarray(mean) + np.stack([np.cos(a), np.sin(a)], axis=1)


def tensor_values(X, omega, S):
    det = X[:, None, 0] * X[None, :, 1] - X[:, None, 1] * X[None, :, 0]
    bracket = det[..., None] * omega
    diff = X[None] - X[:, None]
    symmetric = np.einsum("xyi,zij,xyj->xyz", diff, S, diff)
    return bracket / 2, symmetric / 4


def population(mean, omega, S, M, P):
    """Trigonometric polynomial of degree at most four per variable.

    The regular octagon integrates the population moments exactly. It is
    independent of the finite-bank optimizer and of measured EERD.
    """
    centered = directions(8, np.zeros(2))
    a, b = tensor_values(centered, omega, S)
    cross = (mean[0] * centered[:, 1] - mean[1] * centered[:, 0])[:, None] * omega

    def sq(z):
        return float(np.mean(np.sum((z @ M) * z, axis=-1)))

    c = sq(a) + sq(b)
    return dict(
        C_star=c,
        curvature=sq(a),
        metric_derivative=sq(b),
        straight_extra=sq(cross) / 2,
        horizontal_deformation=float(np.trace(P) / 2 + mean @ P @ mean),
        near_zero=bool(abs(c) < 1e-10),
    )


def coefficients(q, u, blocks, calls=None):
    """Use physical ker J, and M, not a numerically rescaled control space."""
    t = tape(q[None], u[None], calls)
    Hpsi, HF = t.second()
    F, J = t.embedding[0], t.endpoint[0]
    K, solution, H, P = (a[0] for a in _horizontal(t))
    L = solution[:-2]
    J_u = J[:, 2:]
    N = null_space(J_u)
    M = N.T @ F[:, 2:].T @ F[:, 2:] @ N
    T = np.column_stack((H, np.vstack((np.zeros((2, N.shape[1])), N))))
    dF = (Hpsi @ T).transpose(2, 0, 1)
    dJ = (HF @ T).transpose(2, 0, 1)
    dG = dF.transpose(0, 2, 1) @ F + F.T @ dF
    # Differentiate (G_[u,:] H + J_u' nu, J H) = 0 including dnu.
    upper = dG[:, 2:] @ H + dJ[:, :, 2:].transpose(0, 2, 1) @ solution[-2:]
    lower = dJ @ H
    rhs = -np.concatenate((upper, lower), axis=1)
    dsolution = checked(np.linalg.solve(K[None], rhs))
    dL = dsolution[:, :-2]
    raw = dL[0, :, 1] - dL[1, :, 0]
    omega = N.T @ raw
    dH = np.pad(dL[2:], ((0, 0), (2, 0), (0, 0)))
    dP = H.T @ dG[2:] @ H
    cross = (F @ H).T @ (F @ dH)
    dP = dP + cross + cross.transpose(0, 2, 1)
    S = np.linalg.solve(M, dP.reshape(len(M), 4)).reshape(dP.shape)
    audit = dict(
        derivative_solve=inf(K @ dsolution - rhs) / max(1.0, inf(rhs)),
        tangent=inf(J_u @ raw) / max(1.0, inf(raw)),
        projection=inf(N @ omega - raw) / max(1.0, inf(raw)),
        lift=inf(L - blocks.L) / max(1.0, inf(L)),
        metric=inf(P - blocks.P) / max(1.0, inf(P)),
        symmetry=inf(S - S.transpose(0, 2, 1)) / max(1.0, inf(S)),
    )
    fd = []
    for h in (2e-3, 1e-3):
        bracket, dp = _differences(q, u, T, t.end, h, calls)
        s = np.linalg.solve(M, dp.reshape(len(M), 4)).reshape(S.shape)
        fd.append(
            dict(
                h=h,
                bracket_abs=inf(bracket - raw),
                S_abs=inf(s - S),
                bracket_scaled=inf(bracket - raw) / max(1.0, inf(raw)),
                S_scaled=inf(s - S) / max(1.0, inf(S)),
            )
        )
    ok = max(audit.values()) < 1e-7 and max(fd[-1]["bracket_scaled"], fd[-1]["S_scaled"]) < 5e-4
    return dict(
        ok=ok,
        checks=audit,
        fd=fd,
        M=M,
        N=N,
        L=L,
        omega=omega,
        S=S,
        P=P,
        G=F[:, 2:].T @ F[:, 2:],
        centered=population(np.zeros(2), omega, S, M, P),
        biased=population(np.array([0.5, 0.0]), omega, S, M, P),
    )


def finite_circle(c, u, mean):
    """Small E2 diagnostic separate from continuous-law predictions."""
    X = directions(8, mean)
    active = abs(u) >= 3 - 1e-10
    sign = np.sign(u[active])[:, None]
    B = sign * c["N"][active]
    responses = sign * (c["L"][active] @ X.T)
    a, b = tensor_values(X, c["omega"], c["S"])
    result = finite_qp(np.full(8, 1 / 8), c["M"], a - b, B, responses, inward=True)
    return dict(result, X=X)
