"""Fresh E3 projections to one equality branch. Never use teacher acceptances as optima."""

from math import fsum

import numpy as np

from rechunk.geometry.linear import Failure, checked, inf

from .local_derivatives import kkt, tape
from .solver_algebra import box_qp, dual_check

BATCH = 48
ITERATIONS = 20


def excess(x, y, f):
    """Compensated, full-square, signed. Inputs are complete normalized rollouts."""
    return fsum((f - y) * ((x - y) + (x - f)))


def _box_uncertainty(certificate, u, lo, hi):
    """Full-square cost sensitivity from numerical contact with a box face.

    The KKT multipliers refer to half the squared distance. A stationary
    iterate can be within the active-set tolerance and still have nonzero
    slack. Sum both signs of contact and restore the factor of two.
    """
    lower, upper = certificate["lower"], certificate["upper"]
    slack = np.r_[u[lower] - lo[lower], hi[upper] - u[upper]]
    multipliers = np.asarray(certificate["bound_dual"])
    if slack.shape != multipliers.shape:
        raise ValueError("Missing or repeated box multipliers")
    return 2 * fsum(abs(checked(multipliers * slack)))


def _cost(t, source):
    diff = t.psi - source
    F = t.embedding[:, :, 2:]
    J = t.endpoint[:, :, 2:]
    M = F.transpose(0, 2, 1) @ F
    g = np.einsum("ni,nij->nj", diff, F)
    return diff, J, M, g


def _positive(t, diff, J, M, lam):
    """Strong sufficient local test. Allow every tangent to the equality, even on a face."""
    H = M + t.curvature(diff, lam)
    basis = np.linalg.qr(J.transpose(0, 2, 1), mode="complete")[0][:, :, 2:]
    reduced = basis.transpose(0, 2, 1) @ H @ basis
    return np.linalg.eigvalsh((reduced + reduced.transpose(0, 2, 1)) / 2)[:, 0]


def _free(x, U, source, target, options, calls):
    """Unbounded equality branch. Use a fresh primal and dual residual at termination."""
    slots = np.arange(len(U))
    results = [dict(ok=False, reason="unbounded_iterations") for _ in slots]
    U = U.copy()
    for it in range(ITERATIONS):
        t = tape(x[slots], U, calls)
        diff, J, M, g = _cost(t, source[slots])
        r = t.end - target
        rhs = np.hstack((g, r))
        sol = checked(np.linalg.solve(kkt(M, J), -rhs[..., None])[..., 0])
        step, lam = sol[:, :-2], sol[:, -2:]
        dual = g + np.einsum("nij,ni->nj", J, lam)
        ep = np.max(abs(r), axis=1)
        stat = np.max(abs(dual), axis=1)
        norm = np.max(abs(step), axis=1)
        ok = (np.maximum(stat, norm) <= options.stationarity_tol) & (ep <= options.endpoint_tol)
        if ok.any():
            # Recalculate in this subset, including omitted second-order terms.
            subset = tape(x[slots[ok]], U[ok], calls)
            calls["second_derivatives"] += len(subset.U) * U.shape[1]
            eigen = _positive(subset, diff[ok], J[ok], M[ok], lam[ok])
            for j, h in zip(np.flatnonzero(ok), eigen, strict=True):
                slack = 3 - inf(U[j])
                results[slots[j]] = dict(
                    ok=h > 1e-11,
                    reason="ok" if h > 1e-11 else "unbounded_hessian",
                    endpoint=ep[j],
                    step=norm[j],
                    stat=stat[j],
                    actions=U[j],
                    psi=t.psi[j],
                    eig=h,
                    dual=np.linalg.norm(lam[j], 1),
                    slack=slack,
                    iterations=it + 1,
                    inside=slack > max(1e-11, 10 * norm[j]),
                )
        if ok.all():
            break
        U, slots = (U + step)[~ok], slots[~ok]
        if inf(U) > 1e4:
            raise Failure("unbounded_diverged")
    return results


def _bounded(x, u, source, target, options, calls):
    """Separate SQP started at the source label, never at the target's assigned label."""
    lo, hi = np.full_like(u, -3.0), np.full_like(u, 3.0)
    for it in range(ITERATIONS):
        t = tape(x[None], u[None], calls)
        diff, J, M, g = _cost(t, source[None])
        error = target - t.end[0]
        trial, _ = box_qp(M[0], g[0], J[0], error, u, lo, hi, options)
        step = inf(trial - u)
        if step <= options.stationarity_tol and inf(error) <= options.endpoint_tol:
            certificate = dual_check(
                g[0], J[0], u, lo, hi, min(options.active_tol, options.stationarity_tol)
            )
            stat = max(
                certificate[k] for k in ("stationarity", "complementarity", "dual_violation")
            )
            lam = np.array(certificate["equality_dual"])
            h = _positive(t, diff, J, M, lam[None])[0]
            calls["second_derivatives"] += len(u)
            ok = stat <= options.stationarity_tol and inf(u) <= 3 and h > 1e-11
            return dict(
                ok=ok,
                reason="ok" if ok else "bounded_kkt_or_hessian",
                endpoint=inf(error),
                step=step,
                stat=stat,
                actions=u,
                psi=t.psi[0],
                eig=h,
                dual=np.linalg.norm(lam, 1),
                box_uncertainty=_box_uncertainty(certificate, u, lo, hi),
                slack=3 - inf(u),
                iterations=it + 1,
            )
        u = trial
    return dict(ok=False, reason="bounded_iterations")


def _batch(x, u, source, target, options, calls):
    try:
        return _free(x, u, source, target, options, calls)
    except (Failure, ArithmeticError, np.linalg.LinAlgError) as err:
        if len(x) == 1:
            return [
                dict(ok=False, reason="unbounded_" + getattr(err, "reason", type(err).__name__))
            ]
        midpoint = len(x) // 2
        return _batch(
            x[:midpoint], u[:midpoint], source[:midpoint], target, options, calls
        ) + _batch(x[midpoint:], u[midpoint:], source[midpoint:], target, options, calls)


def projections(labels, target, options, calls, envelope):
    """Construct a complete ordered product, retaining all unavailable mass.

    Raw .npz arrays reserve NaN for missing numbers. Boolean masks track exactly
    which solves provide observations. None of these placeholders enters a mean.
    """
    x, u, valid = labels["x"], labels["u"], labels["ok"]
    n, B = u.shape
    shape = (n, n)
    out = dict(weights=np.full(shape, 1 / n**2), both=valid[:, None] & valid[None, :])
    for prefix in ("", "free_"):
        out[prefix + "ok"] = np.zeros(shape, dtype=bool)
        out[prefix + "reason"] = np.full(shape, "label_unavailable", dtype="U64")
        for key in ("excess", "endpoint", "stat", "slack", "eig", "step", "dual", "iterations"):
            out[prefix + key] = np.full(shape, np.nan)
        out[prefix + "actions"] = np.full((*shape, B), np.nan)
    out["free_interior"] = np.zeros(shape, dtype=bool)
    out["cost_uncertainty"] = np.full(shape, np.nan)
    out["box_uncertainty"] = np.full(shape, np.nan)
    out["local_weakness"] = np.zeros(shape, dtype=bool)
    out["source_error"] = np.full(shape, np.nan)
    out["distance_to_assigned"] = np.full(shape, np.nan)
    out["strictly_bounded_check"] = np.zeros(shape, dtype=bool)
    out["envelope_ok"] = np.zeros(shape, dtype=bool)
    out["initialization"] = np.full(shape, "source", dtype="U16")

    def record(pre, i, j, res):
        out[pre + "reason"][i, j] = res["reason"]
        out[pre + "ok"][i, j] = res["ok"]
        for k in ("actions", "endpoint", "stat", "slack", "eig", "step", "dual", "iterations"):
            if k in res:
                out[pre + k][i, j] = res[k]
        if not res["ok"]:
            return
        a, b, f = labels["psi"][i], labels["psi"][j], res["psi"]
        out[pre + "excess"][i, j] = 0.0 if i == j else excess(a, b, f)
        if pre:
            out["free_interior"][i, j] = res["inside"]
            return
        out["envelope_ok"][i, j] = (
            max(abs(f[1::3]).max() * np.sqrt(B * 9.81), abs(target[1]) * np.sqrt(9.81)) <= envelope
        )
        out["source_error"][i, j] = np.linalg.norm(a - f)
        out["distance_to_assigned"][i, j] = np.linalg.norm(b - f)
        # Numerical sensitivity estimate only. Include endpoint duals,
        # numerical box contact, tangential motion and roundoff. Self and
        # strictly interior solutions have no bound multipliers.
        out["box_uncertainty"][i, j] = res.get("box_uncertainty", 0.0)
        bound = (
            2 * res["dual"] * (res["endpoint"] + labels["endpoint"][j])
            + out["box_uncertainty"][i, j]
            + 2 * B * res["step"] * res["stat"]
            + 64
            * np.finfo(float).eps
            * (np.linalg.norm(a - b) + np.linalg.norm(a - f))
            * max(1, np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(f))
        )
        out["cost_uncertainty"][i, j] = 0.0 if i == j else bound
        out["local_weakness"][i, j] = out["excess"][i, j] < -bound

    pairs = np.argwhere(out["both"])
    for start in range(0, len(pairs), BATCH):
        indices = pairs[start : start + BATCH]
        ii, jj = indices.T
        free = _batch(x[jj], u[ii], labels["psi"][ii], target, options, calls)
        for (i, j), solution in zip(indices, free, strict=True):
            record("free_", i, j, solution)
            if solution["ok"] and solution["inside"]:
                candidate = solution
            elif i == j:
                # The exact assignment is a global zero-cost self-projection.
                # It is valid also on a boundary where the free check is inconclusive.
                candidate = dict(
                    ok=True,
                    reason="self",
                    endpoint=labels["endpoint"][i],
                    step=0.0,
                    stat=0.0,
                    actions=u[i],
                    psi=labels["psi"][i],
                    dual=0.0,
                    slack=3 - inf(u[i]),
                    iterations=0,
                )
                out["initialization"][i, j] = "self"
            else:
                try:
                    candidate = _bounded(x[j], u[i], labels["psi"][i], target, options, calls)
                    out["strictly_bounded_check"][i, j] = candidate["ok"]
                except (Failure, ArithmeticError, np.linalg.LinAlgError) as err:
                    candidate = dict(ok=False, reason=getattr(err, "reason", type(err).__name__))
            record("", i, j, candidate)
    return out


def statistics(pairs):
    """Never renormalize onto successful pairs."""
    ok = pairs["ok"]
    finite = pairs["excess"][ok]
    return dict(
        pairs=ok.size,
        pairs_ok=ok.sum(),
        unavailable_mass=1 - ok.mean(),
        eerd=fsum(finite) / ok.size if ok.all() else None,
        min_raw=finite.min() if ok.any() else None,
        negative=int((finite < 0).sum()),
        beyond_noise=int(pairs["local_weakness"].sum()),
        cost_uncertainty=fsum(pairs["cost_uncertainty"][ok]) / ok.size if ok.all() else None,
        box_uncertainty=fsum(pairs["box_uncertainty"][ok]) / ok.size if ok.all() else None,
        free_interior=pairs["free_interior"].sum(),
        free_solved=pairs["free_ok"].sum(),
        fresh_envelope=int((ok & pairs["envelope_ok"]).sum()),
        **{
            "fresh_" + key: np.max(pairs[key][ok]) if ok.any() else None
            for key in ("endpoint", "step", "stat")
        },
        fresh_slack=np.min(pairs["slack"][ok]) if ok.any() else None,
    )
