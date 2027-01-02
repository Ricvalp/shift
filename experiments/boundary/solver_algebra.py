"""Small dense linear systems for Pendulum. No simulator or teacher imports."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, lsq_linear

from rechunk.geometry.box import box_qp as box_qp
from rechunk.geometry.box import dual_check as dual_check
from rechunk.geometry.box import factor
from rechunk.geometry.box import failure_detail as failure_detail
from rechunk.geometry.linear import Failure, checked, inf


@dataclass
class Blocks:
    """Physical actions, scaled input and terminal state. P is horizontal pullback."""

    J: np.ndarray
    A: np.ndarray
    G: np.ndarray
    N: np.ndarray
    L: np.ndarray
    P: np.ndarray
    drift_action: np.ndarray
    log: dict


def blocks(F, H, J, A, drift, opt):
    """F=Psi_U and H=Psi_x. Drift is common to all directions, outside L."""
    G, N = F.T @ F, F.T @ H
    fac = factor(G, J, opt)
    sol = [
        fac.solve(-a, n, compatibility_tol=opt.compatibility_tol)
        for a, n in zip(A.T, N.T, strict=True)
    ]
    L = np.column_stack([s.velocity for s in sol])
    vel = fac.solve(drift, compatibility_tol=opt.compatibility_tol)
    P = (H + F @ L).T @ (H + F @ L)
    return Blocks(
        J,
        A,
        G,
        N,
        L,
        P,
        vel.velocity,
        dict(
            **fac.summary,
            tangent_error=max(s.residual for s in sol + [vel]),
            kkt_error=max(s.stationarity for s in sol + [vel]),
        ),
    )


def support(L, signs, *, mean=None, shape=None, design=None):
    """Signed support over a translated ellipsoid or an independent design."""
    rows = signs[:, None] * L
    if design is not None:
        if mean is not None or shape is not None:
            raise ValueError("use either design points or ellipsoid parameters")
        return checked((rows @ np.asarray(design).T).max(axis=1))
    if shape is None:
        h = np.linalg.norm(rows, axis=1)
    else:
        matrix = np.asarray(shape)
        if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix)[0] < 0:
            raise ValueError("support requires a symmetric PSD shape")
        h = np.sqrt(np.maximum(0, np.einsum("ij,ij->i", rows @ matrix, rows)))
    return checked(h if mean is None else h + rows @ mean)


def penalty(U, C, lam):
    """Squared derivative of sqrt(lambda/B) * (u/C)^5 / 5."""
    return np.diag(lam * (U / C) ** 8 / (len(U) * C**2))


def _rank(J, tol):
    s = np.linalg.svd(J, compute_uv=False)
    return int(np.sum(s > tol))


def polar_inward(J, active, sign, tol):
    """Independent 2-D test. Project onto the orthogonal complement of free columns.

    In one dimension both signs must occur. In two, all nonzero rays must
    positively span their linear span. Borderline angles are undetermined.
    """
    if not active.any():
        return True
    F = J[:, ~active]
    basis = np.linalg.svd(F, full_matrices=True)[0][:, _rank(F, tol) :]
    if basis.shape[1] == 0:
        return True
    rays = basis.T @ (-J[:, active] * sign[active])
    sizes = np.linalg.norm(rays, axis=0)
    if np.any((sizes > 0) & (sizes <= tol)):
        return None
    rays = rays[:, sizes > tol]
    if not rays.size:
        return True
    if len(rays) == 1:
        return bool(rays.min() < 0 < rays.max())
    a = np.sort(np.arctan2(rays[1], rays[0]))
    gap = np.diff(np.r_[a, a[0] + 2 * np.pi]).max()
    if abs(gap - np.pi) <= 1e-10:
        return None
    return bool(gap < np.pi)


def _lp(c, A, b, J, bounds):
    # Equilibrate endpoint rows. Return the original-unit primal residual as well.
    eq = np.c_[J / np.maximum(1e-30, np.linalg.norm(J, axis=1, keepdims=True)), np.zeros(len(J))]
    return linprog(
        c,
        A,
        b,
        eq,
        np.zeros(len(J)),
        bounds=bounds,
        method="highs",
        options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10),
    )


def inward(U, J, active, tol):
    n = len(U)
    signs = np.sign(U)
    rank_tol = tol * np.linalg.norm(J)
    info = dict(
        free_rank=_rank(J[:, ~active], rank_tol),
        inward_polar=polar_inward(J, active, signs, rank_tol),
        unrestricted=not active.any(),
        inward=None,
        gamma=None,
        n=None,
    )
    if not active.any():
        return dict(info, inward=True)
    # gamma can always be zero, so a failed LP is a numerical problem.
    A = np.c_[np.diag(signs)[active], np.ones(active.sum())]
    ans = _lp(np.r_[np.zeros(n), -1], A, np.zeros(len(A)), J, [(-1, 1)] * n + [(0, 1)])
    info.update(inward_status=str(ans.message))
    if ans.success:
        z = checked(ans.x[:-1])
        gamma = float(ans.x[-1])
        err = max(inf(J @ z), inf(z) - 1, float(np.max(A @ ans.x)), 0.0)
        info.update(gamma=gamma, inward_residual=err, n=z.tolist())
        if err <= tol:
            result = gamma > 10 * tol
            if (gamma <= tol or result) and info["inward_polar"] in (None, result):
                info["inward"] = result
    return info


def capacity(U, blk, C):
    """Path-safe reserve. At t=0 enforce the plain box, at t=1 include drift."""
    n = len(U)
    h = np.linalg.norm(blk.L, axis=1)
    A = np.vstack((np.c_[np.eye(n), h], np.c_[-np.eye(n), h]))
    y = U + blk.drift_action
    b = np.r_[C - y, C + y]
    # Delta may move in either direction. These finite bounds are the t=0 box only.
    bounds = list(zip(-C - U, C - U, strict=True)) + [(0, None)]
    ans = _lp(np.r_[np.zeros(n), -1], A, b, blk.J, bounds)
    info = dict(capacity_status=str(ans.message), rho_lin=None)
    if ans.success:
        delta, rho = checked(ans.x[:-1]), float(ans.x[-1])
        err = max(inf(blk.J @ delta), float(np.max(A @ ans.x - b)), inf(U + delta) - C, -rho)
        info.update(capacity_residual=err, capacity_delta=delta.tolist())
        if err <= 1e-9:
            info["rho_lin"] = rho
    return info


def reserve(U, blk, C):
    """Largest nonnegative support radius for this particular reference."""
    h = np.linalg.norm(blk.L, axis=1)
    margin = C - np.abs(U + blk.drift_action)
    if inf(U) > C or margin.min() < 0:
        return 0.0
    return float((margin[h > 0] / h[h > 0]).min()) if np.any(h > 0) else None


def tangent(J, rhs, active, signs, tol):
    """Least residual in the actual orthant, with an independent polar certificate."""
    lo = np.where(active & (signs < 0), 0.0, -np.inf)
    hi = np.where(active & (signs > 0), 0.0, np.inf)
    ans = lsq_linear(J, rhs, bounds=(lo, hi), method="bvls", tol=1e-13)
    v = checked(ans.x)
    r = checked(rhs - J @ v)
    err = max(inf(r), float(np.max(lo - v)), float(np.max(v - hi)))
    threshold = tol * max(1.0, inf(rhs))
    # A separating normal must have nonpositive dot product with every
    # allowed column and vanish on the span of the free columns.
    e = r / max(inf(r), np.finfo(float).tiny)
    dual = J.T @ e
    dual_error = max(inf(dual[~active]), np.max(-signs[active] * dual[active], initial=0.0))
    separation = float(e @ rhs)
    feasible = None
    if err <= threshold:
        feasible = True
    elif (
        ans.success
        and err > 10 * threshold
        and dual_error <= tol * inf(J)
        and separation > 10 * threshold
    ):
        feasible = False
    return dict(
        feasible=feasible,
        cone_residual=err,
        polar_error=float(dual_error),
        separation=separation,
        cone_status=str(ans.message),
    )


def demand(blk, U, C, dx, drift, active, near, tol, opt, include_penalties, *, S=3.0):
    rhs = -blk.A @ dx + drift
    signs = np.sign(U)
    info = tangent(blk.J, rhs, active, signs, tol)
    if near.any() and info["feasible"] is True:
        harder = tangent(blk.J, rhs, active | near, signs, tol)
        if harder["feasible"] is not True:
            info["feasible"] = None

    def record(v, suffix):
        outward = signs * checked(v)
        margin = tol * max(1.0, inf(v))
        flag = None
        if np.any(outward[active] > 10 * margin):
            flag = True
        elif not np.any(outward[active | near] > margin):
            flag = False
        info["blocked" + suffix] = flag
        info["outward" + suffix] = float(outward[active].max()) if active.any() else None
        if not suffix:
            info.update(initial_velocity=v.tolist(), outward_tol=margin)

    record(blk.L @ dx + blk.drift_action, "")
    for lam in [-1, 9, 99, 999] if include_penalties else [-1]:
        name = "_fixed" if lam == -1 else f"_{lam}"
        G = np.eye(len(U)) / (len(U) * S**2) if lam == -1 else blk.G + penalty(U, C, lam)
        g = None if lam == -1 else blk.N @ dx
        try:
            v = factor(G, blk.J, opt).solve(rhs, g, compatibility_tol=opt.compatibility_tol)
            record(v.velocity, name)
        except Failure as err:
            info.update({"blocked" + name: None, "failure" + name: err.reason})
    return info
