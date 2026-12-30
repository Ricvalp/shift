"""E1, E2. Independent Decimal, numerical transport and finite-design QP routes."""

from decimal import Decimal as D
from decimal import localcontext
from math import fsum

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import lsq_linear

from rechunk.io import atomic, write_json


def finite_qp(p, M, W, gradients, demands, *, inward):
    """Radial diagnostic. Positive lambda only. Remove the mean by a null basis.

    In one ordered pair the operator maps (v,lambda) to
    v_y - v_x + M^{-1} B_y.T lambda_xy. Whiten with chol(M).T.
    """
    p, M, W, gradients, demands = map(np.asarray, (p, M, W, gradients, demands))
    n, d = len(p), len(M)
    if (
        np.min(p) <= 0
        or abs(fsum(p) - 1) > 1e-12
        or W.shape != (n, n, d)
        or gradients.shape != (len(demands), d)
        or demands.shape != (len(gradients), n)
        or not np.allclose(M, M.T)
    ):
        raise ValueError("Invalid radial metric, atoms or signed demand dimensions")
    root = np.linalg.cholesky(M).T
    gauge = null_space(p[None])
    maximizers = [
        np.flatnonzero(abs(a - max(a)) <= 1e-12 * max(1.0, max(abs(a)))).tolist() for a in demands
    ]
    selectors = [[j for j, choices in enumerate(maximizers) if y in choices] for y in range(n)]
    rank = int(np.linalg.matrix_rank(gradients)) if len(gradients) else 0
    sharp = rank == len(gradients) and all(len(a) == 1 for a in maximizers)
    nv = (n - 1) * d
    nl = n * sum(map(len, selectors))
    design = np.zeros((n * n * d, nv + nl))
    rhs = np.zeros(len(design))
    unsigned = np.linalg.solve(root.T, gradients.T)
    k = nv
    for x in range(n):
        for y, sel in enumerate(selectors):
            i = (n * x + y) * d
            sl = slice(i, i + d)
            weight = np.sqrt(p[x] * p[y])
            design[sl, :nv] = weight * np.kron(gauge[y] - gauge[x], root)
            design[sl, k : k + len(sel)] = weight * unsigned[:, sel]
            rhs[sl] = weight * (root @ W[x, y])
            k += len(sel)
    sol = lsq_linear(
        design,
        rhs,
        bounds=(np.r_[np.full(nv, -np.inf), np.zeros(nl)], np.inf),
        method="bvls",
        tol=1e-14,
        max_iter=500,
    )
    v = gauge @ sol.x[:nv].reshape(n - 1, d)
    dual = sol.x[nv:]
    residual = design @ sol.x - rhs
    grad = design.T @ residual
    mean = float(np.max(abs(p @ v)))
    kkt = float(
        max(
            np.max(abs(grad[:nv])),
            np.max(np.maximum(-dual, 0), initial=0.0),
            np.max(abs(np.minimum(dual, grad[nv:])), initial=0.0),
        )
    )
    ok = sol.success and max(kkt, mean) < 1e-9
    return dict(
        ok=ok,
        coefficient=float(residual @ residual),
        v=v,
        multipliers=dual,
        kkt=kkt,
        mean_error=mean,
        active_rank=rank,
        maximizers=maximizers,
        selectors=selectors,
        inward=bool(inward),
        iterations=sol.nit,
        message=sol.message,
        interpretation=(
            "unavailable" if not ok or not inward else "sharp" if sharp else "lower_bound"
        ),
    )


def fixture_qp(atoms):
    x = np.asarray(atoms, dtype=np.float64)
    W = (x[None, :] - x[:, None])[..., None] ** 2 * np.ones(2) / 8
    return finite_qp(
        np.full(len(x), 1 / len(x)),
        2 * np.eye(2),
        W,
        np.eye(2),
        np.tile(x / 2, (2, 1)),
        inward=True,
    )


def _legendre(n, x):
    p, q = D(0), D(1)
    for k in range(1, n + 1):
        p, q = q, ((2 * k - 1) * x * q - (k - 1) * p) / k
    return q, n * (p - x * q) / (1 - x * x)


def decimal_law(law, n):
    if law in ("two", "three"):
        return list(map(D, [-1, 1] if law == "two" else [-1, 0, 1])), [D(1) / n] * n
    if law not in ("uniform", "biased"):
        raise ValueError(law)
    nodes = []
    masses = []
    for approx in np.polynomial.legendre.leggauss(n)[0]:
        x = D(str(approx))
        for _ in range(5):
            p, dp = _legendre(n, x)
            x -= p / dp
        _, dp = _legendre(n, x)
        # Uniform probability on [-1,1] or [-2,-1].
        nodes.append(x if law == "uniform" else (x - 3) / 2)
        masses.append(1 / ((1 - x * x) * dp**2))
    return nodes, masses


def _initial(e, method):
    if method == "cleared":
        return -e / 2 - e * e.sqrt()
    if method == "larger":
        return -e
    if method == "positive":
        return e / 4
    return D(0)


def _decimal_t(x, e, method, v):
    if method == "zero_pair":
        return D(0) if x > 0 else -2 * (1 - e) * e / (1 + (1 - e) ** 2)
    if method == "one_sided" and x > 0:
        return D(0)
    radial = _initial(e, method)
    if method in ("qp", "witness"):
        # Fix the free common gauge by contact of the maximizing atom.
        if x == e:
            return D(0)
        radial = 1 - ((1 + (1 + e) ** 2) / 2).sqrt()
        radial += e**2 * v
    return 1 + (radial - 1) * (2 / (1 + (1 + x) ** 2)).sqrt()


def decimal_cell(nodes, p, e, method, offsets):
    """High precision scalar route. Use the vertex to avoid subtracting two O(e²) costs."""
    x = [e * q for q in nodes]
    ts = [
        [_decimal_t(a, e, method, D(str(o))) for o in row]
        for a, row in zip(x, offsets, strict=True)
    ]
    vs = [[a - (1 + a) * t for t in r] for a, r in zip(x, ts, strict=True)]
    n = len(x)
    zero = D(0)
    deformation = sum(p[i] * (a * a + sum(u * u for u in ts[i] + vs[i])) for i, a in enumerate(x))
    gaps = np.empty((n, n))
    free = np.empty((n, n, 2))
    total = zero
    for i in range(n):
        for j, y in enumerate(x):
            m = 1 + (1 + y) ** 2
            gap = zero
            for k in range(2):
                vertex = (ts[i][k] + (1 + y) * (y - vs[i][k])) / m
                free[i, j, k] = vertex
                best = min(zero, vertex)
                t = ts[j][k]
                gap += m * (t - best) * ((t - vertex) + (best - vertex))
            if i == j:
                gap = zero
            gaps[i, j] = gap
            total += p[i] * p[j] * gap
    return dict(
        E=total,
        deformation=deformation,
        t=np.array(ts, dtype=float),
        free=free,
        gaps=gaps,
        feasible=all(t <= 0 for r in ts for t in r),
    )


def _fiber(x):
    """Affine coordinates z=b(x)+A(x)t. x is batched."""
    base = np.zeros((len(x), 5))
    base[:, 0] = x
    base[:, 3:] = x[:, None]
    A = np.zeros((len(x), 5, 2))
    A[:, 1:3] = np.eye(2)
    A[:, 3:] = -(1 + x[:, None, None]) * np.eye(2)
    return base, A


def _rk4(x, t0, steps, one_sided=False):
    """Integrate via the normal equations of the *embedding*, independently of the vertex."""
    t = np.broadcast_to(t0, (len(x), 2)).copy()
    dx = x[:, None] / steps

    def field(s, t):
        _, A = _fiber(s)
        tangent = np.zeros((len(x), 5, 1))
        tangent[:, 0, 0] = 1
        tangent[:, 3:, 0] = 1 - t
        At = A.swapaxes(-1, -2)
        v = -dx * np.linalg.solve(At @ A, At @ tangent)[..., 0]
        if one_sided:
            v = np.where((t >= 0) & (v > 0), 0, v)
        return v

    for i in range(steps):
        s = x * i / steps
        k1 = field(s, t)
        k2 = field(s + dx[:, 0] / 2, t + k1 / 2)
        k3 = field(s + dx[:, 0] / 2, t + k2 / 2)
        k4 = field(s + dx[:, 0], t + k3)
        t += (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t


def _project(x, z):
    """All ordered fresh box QPs by active set enumeration. Return free optima as well."""
    b, A = _fiber(x)
    At = A.swapaxes(-1, -2)
    G = At @ A
    rhs = At[None] @ (z[:, None, :, None] - b[None, :, :, None])
    free = np.linalg.solve(G[None], rhs)[..., 0]
    best = np.full_like(free, np.nan)
    residual = np.full(free.shape[:2], np.inf)
    for i in range(4):
        active = np.flatnonzero([i & 1, i & 2])
        E = np.eye(2)[active]
        # Blocks in batch over target points and all source points.
        K = np.zeros((len(x), 2 + len(E), 2 + len(E)))
        K[:, :2, :2] = G
        K[:, 2:, :2] = E
        K[:, :2, 2:] = E.T
        b_rhs = np.pad(rhs, ((0, 0), (0, 0), (0, len(E)), (0, 0)))
        sol = np.linalg.solve(K[None], b_rhs)[..., 0]
        violation = np.maximum(sol[..., :2].max(-1), np.max(-sol[..., 2:], axis=-1, initial=0))
        keep = violation < residual
        best[keep] = sol[..., :2][keep]
        residual[keep] = violation[keep]
    if np.max(residual) > 1e-13:
        raise ArithmeticError("Affine fixture KKT failed")
    return free, best, b[None] + (A[None] @ best[..., None])[..., 0]


def generic_cell(x, e, method, t0, steps, offsets):
    if method in ("qp", "witness"):
        # Recover t0 by transporting the top contact back from +e, using a reversed ODE.
        # Equivalently solve for t0 in the numerical forward flow, which is affine.
        a = _rk4(np.array([e]), 0.0, steps)[0]
        diff = _rk4(np.array([e]), 1.0, steps)[0] - a
        t0 = -a / diff + e**2 * offsets
    t = _rk4(x, t0, steps, one_sided=method == "one_sided")
    if method == "zero_pair":
        # Contact at the positive atom then fresh *bounded* projection to the negative.
        t[1] = 0
        t[0] = _project(x, _fiber(x)[0][1:])[1][0, 0]
    b, A = _fiber(x)
    z = b + (A @ t[..., None])[..., 0]
    free, best, fresh = _project(x, z)
    gap = np.sum((fresh - z[None]) * ((z[:, None] - z[None]) + (z[:, None] - fresh)), axis=-1)
    np.fill_diagonal(gap, 0.0)
    return dict(t=t, z=z, free=free, best=best, gaps=gap)


def _design(pilot=False):
    for n in (8, 16) if pilot else (32, 64):
        for method in ("cleared", "larger", "uncleared"):
            yield "uniform", n, method, 4, 1 / 15
    for n, law, methods in (
        (2, "two", [("cleared", 4, 1 / 2), ("zero_pair", 4, 0.0), ("one_sided", 2, 1 / 4)]),
        (3, "three", [("cleared", 4, 1 / 4), ("qp", 4, 7 / 180), ("witness", 4, 7 / 180)]),
        (8, "biased", [("uncleared", 4, 1 / 240), ("positive", 4, 1 / 240)]),
    ):
        for method, power, target in methods:
            yield law, n, method, power, target


def counts(pilot):
    scales = 3 if pilot else 13
    rows = list(_design(pilot))
    return dict(
        fixture_cells=scales * len(rows), fixture_pairs=scales * sum(n * n for _, n, *_ in rows)
    )


def interval_support(low, high, probe):
    """Analytic response t'(0)=1/2. Compare the label-only and path-safe problems."""
    h = max(low / 2, high / 2)
    return dict(
        interval=[low, high],
        h=h,
        labels_only_minimum=min(0.0, -h),
        vertical_minimum=min(0.0, -max(0.0, h)),
        probe=probe,
        probe_max_demand=probe + h,
        probe_at_origin=probe,
        probe_labels=probe + h <= 0,
        probe_vertical=probe + max(0.0, h) <= 0,
    )


def run_fixture(out, pilot):
    qps = {k: fixture_qp(x) for k, x in (("two", [-1, 1]), ("three", [-1, 0, 1]))}
    write_json(out / "finite-qp.json", qps)
    # Continuous extrema are analytic. No quadrature node is used to set these supports.
    write_json(
        out / "support.json",
        dict(
            uniform=interval_support(-1, 1, -0.5),
            biased=interval_support(-2, -1, 0.25),
            fixture_metric=2 * np.eye(2),
            coordinates="r",
            curvature=0.0,
            W="(Y-X)^2/8 per coordinate",
        ),
    )
    rows = []
    for law, n, method, power, pred in _design(pilot):
        offsets = np.zeros((n, 2))
        if method == "qp":
            if not qps["three"]["ok"]:
                rows.append(
                    dict(
                        study="fixture",
                        law=law,
                        n=n,
                        method=method,
                        available=False,
                        reason="finite_qp",
                    )
                )
                continue
            v = qps["three"]["v"]
            offsets = v - v[-1]
        if method == "witness":
            offsets[:2] = np.array([[7 / 20], [11 / 40]])
        for j in (4, 10, 16) if pilot else range(4, 17):
            e = 2.0**-j
            references = []
            for digits in (42, 82):
                with localcontext() as ctx:
                    ctx.prec = digits
                    nodes, weights = decimal_law(law, n)
                    result = decimal_cell(nodes, weights, D(2) ** -j, method, offsets)
                    references.append(result)
            x = e * np.asarray(nodes, dtype=float)
            p = np.asarray(weights, dtype=float)
            prob = p[:, None] * p[None]
            low, high = references
            generic = []
            for steps in (4, 16):
                generic.append(
                    generic_cell(x, e, method, float(_initial(D(2) ** -j, method)), steps, offsets)
                )
            a, b = generic

            def integrate(gaps, prob=prob):
                return fsum((gaps * prob).ravel())

            ref = float(high["E"])
            numerical = integrate(b["gaps"])
            shift = method != "positive"
            feasible = high["feasible"] and shift
            refinement = abs(numerical - integrate(a["gaps"])) / e**power
            err = abs(ref - numerical) / e**power
            precise = float(abs(low["E"] - high["E"])) / e**power
            # A zero excess has a meaningful absolute error but no logarithmic slope.
            noise = max(refinement, err, precise) > 1e-6 or numerical < 0 or ref < 0 or pred == 0
            name = f"{law}-{n}-{method}-j{j}"
            with atomic(out / "pairs" / f"{name}.npz") as tmp:
                np.savez_compressed(
                    tmp,
                    x=x,
                    p=p,
                    weights=prob,
                    t=high["t"],
                    fresh_unconstrained=high["free"],
                    fresh=np.minimum(high["free"], 0),
                    excess=high["gaps"],
                    unconstrained_excess=(1 + (1 + x) ** 2)[None, :]
                    * np.sum((high["t"][None] - high["free"]) ** 2, axis=-1),
                    fresh_slack=-np.max(np.minimum(high["free"], 0), axis=-1),
                    generic_excess=b["gaps"],
                    coarse_excess=a["gaps"],
                    generic_t=b["t"],
                    generic_fresh=b["best"],
                    generic_unconstrained=b["free"],
                )
            deformation_pred = (
                (5 / 3 if method == "cleared" else 14 / 3 if method == "larger" else None)
                if law == "uniform"
                else None
            )
            rows.append(
                dict(
                    study="fixture",
                    law=law,
                    n=n,
                    j=j,
                    eps=e,
                    method=method,
                    power=power,
                    available=feasible,
                    query_feasible=high["feasible"],
                    origin_feasible=shift,
                    reason="ok" if feasible else "origin" if not shift else "assignment",
                    target=pred if feasible else None,
                    coefficient=ref / e**power if feasible else None,
                    abs_difference=abs(ref / e**power - pred) if feasible else None,
                    eerd=ref if feasible else None,
                    reference_decimal=str(high["E"]) if feasible else None,
                    numerical=numerical if feasible else None,
                    deformation=float(high["deformation"]) / e**2 if feasible else None,
                    deformation_target=deformation_pred,
                    admissible_free_mass=integrate((high["free"] < 0).all(-1)),
                    max_label_error=np.max(abs(b["t"] - high["t"])),
                    max_free_error=np.max(abs(b["free"] - high["free"])),
                    max_projection_error=np.max(abs(b["best"] - np.minimum(high["free"], 0))),
                    max_assignment=np.max(high["t"]),
                    max_generic_assignment=np.max(b["t"]),
                    refinement=refinement,
                    precision_delta=precise,
                    generic_error=err,
                    noise=noise,
                    negative=int(np.sum(b["gaps"] < 0)),
                    min_raw=float(b["gaps"].min()),
                    pairs=n * n,
                    raw=f"pairs/{name}.npz",
                )
            )
    return rows
