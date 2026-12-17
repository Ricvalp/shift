"""Scalar appendix regression. The chart and stationary roots are scalar-only."""

from __future__ import annotations

from itertools import product

import numpy as np

from rechunk.io import write_csv, write_json, write_text

from . import numerics as num
from .study import METHODS


def trajectory(kappa, commands, h=(0.0, 0.0, 0.0)):
    states = [h]
    for u in commands:
        a, b, _ = states[-1]
        states.append((b, a + u + kappa * b * b, u))
    return np.asarray(states)


def reduced(k, point, r):
    a, b = point
    return np.array([r, r - a - k * b**2, -b - k * r**2, -r])


def projection(k, point, source):
    """Solve all real stationary roots. The objective is 2 ||reduced - source||²."""
    a, b = point
    rs, u0, u1, u2 = source
    # Squared distance derivative / 4.
    polynomial = [2 * k**2, 0.0, 3 + 2 * k * (b + u1), -(rs + a + k * b**2 + u0 - u2)]
    roots = np.roots(np.trim_zeros(polynomial, trim="f"))
    candidates = []
    # When the source is itself on this fiber, rs is an exact stationary
    # root. Preserve it alongside the roots of the rounded polynomial.
    if np.array_equal(reduced(k, point, rs), source):
        candidates.append(dict(r=rs, cost=0.0, gradient=0.0, hessian=4 * (3 + 4 * k * k * rs**2)))
    for z in roots:
        if abs(z.imag) > 32 * num.EPS * max(1.0, abs(z.real)):
            continue
        r = z.real
        diff = reduced(k, point, r) - source
        gradient = 4 * np.dot([1.0, 1.0, -2 * k * r, -1.0], diff)
        curvature = 4 * (3 + 2 * k * (b + u1) + 6 * k * k * r * r)
        if curvature > 0:
            candidates.append(
                dict(r=r, cost=2 * (diff @ diff), gradient=gradient, hessian=curvature)
            )
    if not candidates:
        raise num.Unresolved("No scalar minimum among real stationary roots")
    return min(candidates, key=lambda x: x["cost"]), candidates


def assignment(k, point, via, method, cfg):
    a, b = point
    p0 = b - k * a * a
    prefix = [p0, a - k * p0**2, 0.0]
    query = trajectory(k, prefix)[-1]
    legs, roots = [], []
    if method == "direct":
        opt, roots = projection(k, point, np.zeros(4))
        r = opt["r"]
    else:
        value = np.zeros(1)
        for start, end in ((np.zeros(2), via), (via, point)):
            da, db = end - start
            if da == 0 and db == 0:
                continue

            def tangent(t, r, b0=start[1], da=da, db=db):
                return (da + 2 * k * (b0 + t * db - r) * db) / (3 + 4 * k * k * r * r)

            value = num.integrate(tangent, value, cfg["solver"], legs)
        r = value[0]
    z = reduced(k, point, r)
    u = [*z[1:], 0.0]
    states = trajectory(k, u, query)
    return dict(
        point=point,
        prefix=prefix,
        query=query,
        via=via,
        r=r,
        z=z,
        commands=u,
        states=states,
        legs=legs,
        direct_minima=roots,
        prefix_error=np.linalg.norm(query[:2] - point),
        endpoint=np.linalg.norm(states[-1]),
    )


def scalar_cell(cfg, k, beta, eps, method):
    mean = np.array([0.0, beta])
    points = eps * (mean + np.array(list(product((-1.0, 1.0), repeat=2))))
    via = eps * mean if method == "mean" else np.zeros(2)
    queries = [assignment(k, x, via, method, cfg) for x in points]
    pairs = []
    for i, j in product(range(4), repeat=2):
        source, target = queries[i], queries[j]
        z, point, assigned = source["z"], target["point"], target["r"]
        opt, minima = projection(k, point, z)
        delta = assigned - opt["r"]
        integral = sum(
            w
            * (1 - t)
            * 4
            * (3 + 2 * k * (point[1] + z[2]) + 6 * k * k * (opt["r"] + t * delta) ** 2)
            * delta**2
            for t, w in num.quadrature(cfg["solver"]["order"])
        )
        diff = target["z"] - z
        da, db = point - source["point"]
        pairs.append(
            dict(
                source=i,
                target=j,
                projection=opt,
                minima=minima,
                excess=integral,
                delta=delta,
                raw_squared=da**2 + 2 * db**2 + 2 * (diff @ diff),
                naive=2 * (diff @ diff) - opt["cost"],
                linear=opt["gradient"] * delta,
            )
        )
    eerd = np.mean([p["excess"] for p in pairs])
    first_error = max(q["prefix_error"] for q in queries)
    terminal_error = max(q["endpoint"] for q in queries)
    return (
        dict(
            kappa=k,
            beta=beta,
            epsilon=eps,
            method=method,
            eerd=eerd,
            quartic=eerd / eps**4,
            pairs=len(pairs),
            prefix_error=first_error,
            max_endpoint=terminal_error,
            mean_abs_linear=np.mean([abs(p["linear"]) for p in pairs]),
        ),
        queries,
        pairs,
    )


def regression(row):
    """Compare a completed cell to the independent expansion in docs/arm.md."""
    eps = row["epsilon"]
    if row["kappa"] == 0:
        # Roundoff in an O(eps) assignment contributes squared error.
        return {"prediction": 0.0, "regression_check": bool(0 <= row["eerd"] <= 1e-26 * eps**2)}
    if row["kappa"] != 1 or row["beta"] not in (0, 1):
        raise ValueError("The expansion is defined for kappa=1 and beta in {0, 1}")

    # Q = EERD / eps**4 = C0 + C1*eps + O(eps**2). The biased law
    # need not cancel odd powers. Keep C0 alone as the plotted limit.
    beta = int(row["beta"])
    numerator, biased_slope = {
        "direct": ((16, 32), -352 / 243),
        "straight": ((12, 16), 80 / 729),
        "mean": ((12, 12), 0.0),
    }[row["method"]]
    limit = numerator[beta] / 27
    slope = beta * biased_slope
    remainder = row["quartic"] - (limit + eps * slope)
    return {
        "prediction": limit,
        "predicted_quartic_slope": slope,
        "quartic_remainder": remainder,
        "regression_check": bool(abs(remainder) <= 1e-6) if eps == 1e-4 else None,
    }


def run_scalar(cfg, out):
    rows, flags = [], []
    for k, beta, eps, method in product((0.0, 1.0), (0, 1), cfg["scalar_scales"], METHODS):
        cell = f"k{int(k)}-b{beta}-{eps}-{method}"
        try:
            row, queries, pairs = scalar_cell(cfg, k, beta, eps, method)
            row.update(regression(row))
            valid = (
                row["max_endpoint"] < cfg["endpoint_atol"]
                and row["prefix_error"] < cfg["endpoint_atol"]
                and row["eerd"] >= 0
            )
            row["status"] = "resolved" if valid else "unresolved"
            if not valid:
                flags.append(f"{cell} unresolved")
            if row["regression_check"] is False:
                detail = (
                    f"quartic remainder {row['quartic_remainder']:.8g}"
                    if k
                    else f"EERD {row['eerd']:.8g}"
                )
                flags.append(f"{cell} regression mismatch, {detail}")
            write_json(out / "cells" / (cell + ".json"), dict(queries=queries, pairs=pairs))
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            flags.append(f"{cell} {exc}")
            row = dict(
                kappa=k, beta=beta, epsilon=eps, method=method, status="failed", reason=str(exc)
            )
        rows.append(dict(row, cell_id=cell))
    write_csv(out / "diagnostics.csv", rows)
    write_json(
        out / "summary.json",
        dict(mode="scalar", cfg=cfg, rows=rows, flags=flags, weights="W_j = I_4, j = 0,...,3"),
    )
    write_text(out / "failures.txt", "\n".join(flags or ["No failed scalar checks."]) + "\n")
