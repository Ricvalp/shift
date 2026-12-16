"""Dense rank-revealing weighted equality solves. No AD or simulator imports."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, solve_triangular


class Failure(Exception):
    """An expected, reportable numerical rejection."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details


def checked(x):
    if not np.all(np.isfinite(x)):
        raise Failure("nonfinite")
    return x


def inf(x):
    return float(checked(np.max(np.abs(x), initial=0.0)))


@dataclass
class Solution:
    velocity: np.ndarray
    multiplier: np.ndarray
    residual: float
    stationarity: float


class Factor:
    """Factor M=L L' and D L^(-T). Never form an inverse or normal equations for D."""

    def __init__(self, M, D, *, rank_rtol=1e-6, max_condition=1e10, rank_margin=1.2):
        self.M = checked(np.asarray(M, dtype=np.float64))
        self.D = checked(np.asarray(D, dtype=np.float64))
        if self.M.shape != (self.D.shape[1],) * 2 or not np.allclose(
            self.M, self.M.T, atol=1e-14, rtol=1e-14
        ):
            raise ValueError("M must be symmetric with D.shape[1] rows")
        try:
            self.lower = np.linalg.cholesky(self.M)
        except np.linalg.LinAlgError as exc:
            raise Failure("conditioning", detail="nonpositive metric") from exc
        self.whitened = checked(self._forward(self.D.T).T)
        self.left, self.s, self.right_t = np.linalg.svd(self.whitened, full_matrices=False)
        checked(self.s)
        self.cutoff = float(np.max(self.s, initial=0.0) * rank_rtol)
        self.rank = int(np.sum(self.s > self.cutoff))
        self.nullity = int(self.D.shape[1] - self.rank)
        self.condition = float(self.s[0] / self.s[self.rank - 1]) if self.rank else None
        self.metric_condition = float(checked(np.linalg.cond(self.M)))
        self.summary = {
            "rank": self.rank,
            "spectrum": self.s.tolist(),
            "nullity": self.nullity,
            "unique_tangent": self.nullity == 0,
            "condition": self.condition,
            "metric_condition": self.metric_condition,
            "rank_rtol": rank_rtol,
            "rank_cutoff": self.cutoff,
        }
        if self.metric_condition > max_condition or (self.condition or 0) > max_condition:
            raise Failure("conditioning", **self.summary)
        if self.cutoff and np.any(
            (self.s >= self.cutoff / rank_margin) & (self.s <= self.cutoff * rank_margin)
        ):
            raise Failure("unstable_rank", **self.summary)

    def _forward(self, a):
        return solve_triangular(self.lower, a, lower=True, check_finite=False)

    def rows(self):
        """Well-spanning equality rows for nonlinear optimization."""
        if self.rank == self.D.shape[0]:
            return np.arange(self.rank)
        if self.rank == 0:
            return np.empty(0, dtype=int)
        _, _, order = qr(self.left[:, : self.rank].T, mode="economic", pivoting=True)
        return order[: self.rank]

    def solve(self, b, gradient=None, *, compatibility_tol=1e-8):
        """Minimize 1/2 v'Mv + gradient'v subject to Dv=b."""
        b = checked(np.asarray(b, dtype=np.float64))
        g = (
            np.zeros(self.M.shape[0])
            if gradient is None
            else checked(np.asarray(gradient, dtype=np.float64))
        )
        if b.shape != (self.D.shape[0],) or g.shape != (self.D.shape[1],):
            raise ValueError("wrong linear system dimensions")
        y0 = -self._forward(g)
        left = self.left[:, : self.rank]
        sv = self.s[: self.rank]
        c = left.T @ (b - self.whitened @ y0) / sv
        y = y0 + self.right_t[: self.rank].T @ c
        nu = checked(-left @ (c / sv))
        v = checked(solve_triangular(self.lower, y, trans="T", lower=True))
        residual = inf(self.D @ v - b)
        stationarity = inf(self.M @ v + g + self.D.T @ nu)
        if residual > compatibility_tol * max(1.0, inf(b)):
            raise Failure("incompatible", linear_residual=residual, **self.summary)
        if stationarity > compatibility_tol * max(1.0, inf(g), inf(self.M @ v)):
            raise Failure("conditioning", kkt_residual=stationarity, **self.summary)
        return Solution(v, nu, residual, stationarity)
