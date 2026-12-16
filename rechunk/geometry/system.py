"""Common endpoint algebra and full-history validation for optimization and lifting."""

import numpy as np

from .linear import Factor, Failure, checked, inf


class System:
    def __init__(self, ad, expert, rows, bounds, options, method, samples):
        self.ad = ad
        self.expert = expert
        self.options = options
        self.rows = rows
        self.bounds = bounds
        self.B, self.a = expert.shape
        self.method = method
        self.samples = samples
        self.log = ad.log
        self.rank = None

        # The last action slot of every history is an exact copy. Eliminate those
        # action variables, then independently check the full derivative and endpoint.
        h = len(ad.h0)
        if not set(range(h - self.a, h)).issubset(rows):
            raise ValueError("the last command rows must be retained")
        self.free_rows = rows[rows < h - self.a]
        self.log.update(
            full_endpoint_dim=h,
            independent_endpoint_dim=len(rows),
            endpoint_rows=rows.tolist(),
            free_actions=expert.size - self.a,
            max_kkt_residual=0.0,
            max_tangent_residual=0.0,
            max_condition_seen=0.0,
            max_metric_condition_seen=0.0,
        )
        self.require_bounds(expert)
        self.anchor, self.target = ad.values(ad.prefix(0.0), expert)
        self.log["target"] = self.target

    def require_bounds(self, u):
        checked(u)
        if self.bounds is not None:
            lo, hi = self.bounds
            if np.any(u < lo) or np.any(u > hi):
                raise Failure("bounds", max_violation=float(np.maximum(lo - u, u - hi).max()))

    def action(self, free):
        u = np.empty_like(self.expert)
        u[:-1] = free.reshape(self.B - 1, self.a)
        u[-1] = self.expert[-1]
        return u

    def factor(self, z):
        """Audit full rank before and after the structural elimination."""
        opt = self.options
        kwargs = dict(
            rank_rtol=opt.rank_rtol,
            max_condition=opt.max_condition,
            rank_margin=opt.rank_margin,
        )
        M = np.eye(self.expert.size) / self.B if self.method == "fixed" else z.M
        if not np.array_equal(z.D[-self.a :], np.eye(self.expert.size)[-self.a :]):
            raise ValueError("step must retain the actual command exactly")
        self.log["raw_spectrum"] = checked(np.linalg.svd(z.D[self.rows], compute_uv=False))
        try:
            full = Factor(M, z.D[self.rows], **kwargs)
        except Failure as exc:
            # Retain the offending spectrum even on the first derivative call.
            if "spectrum" in exc.details:
                self.log.update(exc.details)
            raise
        self.log.update(full.summary)
        self.log["max_condition_seen"] = max(self.log["max_condition_seen"], full.condition or 0)
        self.log["max_metric_condition_seen"] = max(
            self.log["max_metric_condition_seen"], full.metric_condition
        )
        if self.rank is None:
            self.rank = full.rank
            self.log["initial_factor"] = full.summary
        elif full.rank != self.rank:
            raise Failure("rank_change", expected=self.rank, **full.summary)
        free = Factor(M[: -self.a, : -self.a], z.D[self.free_rows, : -self.a], **kwargs)
        if free.rank + self.a != full.rank:
            raise Failure("unstable_rank", full=full.summary, reduced=free.summary)
        self.log["reduced_factor"] = free.summary
        return free

    def direction(self, z, factor, rhs, mixed=None):
        d = factor.solve(
            rhs[self.free_rows],
            mixed[: -self.a] if mixed is not None else None,
            compatibility_tol=self.options.compatibility_tol,
        )
        velocity = np.zeros_like(self.expert)
        velocity[:-1] = d.velocity.reshape(self.B - 1, self.a)
        residual = inf(z.D @ velocity.ravel() - rhs)
        self.log["max_kkt_residual"] = max(self.log["max_kkt_residual"], d.stationarity)
        self.log["max_tangent_residual"] = max(self.log["max_tangent_residual"], residual)
        if residual > self.options.compatibility_tol * max(1.0, inf(rhs)):
            raise Failure("incompatible", full_linear_residual=residual)
        return velocity

    def validate(self, s, u, save=False):
        self.require_bounds(u)
        h = self.ad.prefix(s)
        psi, end = self.ad.values(h, u)
        residual = end - self.target
        error = inf(residual)
        change = u - self.expert
        objective = float(checked(0.5 * np.sum((psi - self.anchor) ** 2)))
        if s == 1:
            self.log.update(
                endpoint_error=error,
                endpoint_residual=residual,
                objective=objective,
                action_change_inf=inf(change),
                action_change_l2=float(checked(np.linalg.norm(change))),
            )
        if error > self.options.endpoint_tol or not np.array_equal(end[-self.a :], self.expert[-1]):
            raise Failure("endpoint", s=s, full_residual=residual)
        if save:
            self.samples.append(
                dict(
                    s=s,
                    u=u.copy(),
                    query=h.detach().cpu().numpy(),
                    end=end,
                    endpoint_error=error,
                    objective=objective,
                )
            )
