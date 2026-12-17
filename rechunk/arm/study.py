"""Deterministic two-link protocol. Every ordered pair is a distinct solve."""

from __future__ import annotations

import math
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from rechunk.io import digest, read_json, write_csv, write_json, write_text

from . import coefficients as theory
from . import mechanics as plant
from . import numerics as num

METHODS = ("direct", "straight", "mean")
ANGLES = {"bent": np.pi / 2, "extended": 0.0}
SCALES = (
    0.0001,
    0.00015,
    0.00022,
    0.00032,
    0.00047,
    0.00068,
    0.001,
    0.0015,
    0.0022,
    0.0032,
    0.0047,
    0.0068,
    0.01,
    0.015,
    0.022,
    0.032,
    0.04,
    0.05,
)
FAILURES = (ArithmeticError, np.linalg.LinAlgError)


def validate(cfg):
    if cfg["mode"] not in ("main", "waypoint", "scalar"):
        raise ValueError(f"Unknown experiment 0 mode {cfg['mode']}")
    if tuple(cfg["scales"]) != SCALES:
        raise ValueError("The paper grid has exactly 18 prescribed ordered scales")
    for key in ("waypoint_scales", "refine_scales", "scalar_scales"):
        scales = cfg[key]
        if sorted(set(scales)) != scales or not {0.0001, 0.001} <= set(scales) <= set(SCALES):
            raise ValueError(f"Invalid scale subset in {key}")
    if cfg["waypoints"] != [i / 2 for i in range(-2, 7)]:
        raise ValueError("Expected the prescribed nine waypoints")
    main, tighter = cfg["solver"], cfg["tighter"]
    for k in ("rtol", "atol", "newton_ulps"):
        if not (0 < tighter[k] < main[k]):
            raise ValueError(f"Invalid refinement for {k}")
    if tighter["rtol"] < 100 * num.EPS or main["rtol"] > 3e-12:
        raise ValueError("Use DOP853 tolerances in [100 machine eps, 3e-12]")
    if main["order"] != 5 or tighter["order"] <= main["order"]:
        raise ValueError("Primary quadrature must have five nodes and refinement more")
    for key in ("newton_max", "backtracks"):
        if type(cfg[key]) is not int or cfg[key] < 2:
            raise ValueError(f"{key} must permit at least two iterations")
    for key in (
        "endpoint_atol",
        "rank_rtol",
        "pair_linear_rtol",
        "cell_linear_rtol",
        "quadrature_rtol",
        "refine_rtol",
    ):
        if not (0 < cfg[key] < 1):
            raise ValueError(f"Invalid threshold {key}")


def _assignment(theta, x, waypoint, method, settings, cfg):
    started = perf_counter()
    row = dict(x=x, waypoint=waypoint, solver={}, status="failed")
    try:
        h = plant.query(theta, x)
        row.update(
            h=h,
            prefix=plant.prefix(theta, x),
            prefix_linear_error=h[:4] - np.r_[x[:2] - x[2:], x[:2]],
        )
        first_order = plant.linear_r(theta, h)
        if method == "direct":
            r, _, _ = num.project(theta, h, np.zeros(8), first_order, settings, cfg, row["solver"])
        else:
            legs = row["solver"]["legs"] = []
            r = num.lift(theta, x, waypoint, settings, legs)
        u = plant.commands(theta, h, r)
        z = plant.embed(theta, h, r)
        states = plant.rollout(theta, h, u)
        diag = plant.diagnostics(theta, h, r, cfg["rank_rtol"])
        row.update(
            r=r,
            commands=u,
            states=states,
            z=z,
            **diag,
            first_order=first_order,
            first_order_error=np.linalg.norm(r - first_order),
        )
        if theta == 0.0:
            reflected = plant.embed(theta, plant.query(theta, -x), -r)
            row["odd_error"] = np.linalg.norm(reflected + z)
        if diag["endpoint_inf"] > cfg["endpoint_atol"] or diag["rank"] != 6:
            raise num.Unresolved("Assignment endpoint or rank failed")
        row["status"] = "ok"
    except FAILURES as exc:
        row["reason"] = str(exc)
    row["seconds"] = perf_counter() - started
    return row


def _pair(theta, queries, i, j, settings, cfg, compare):
    started = perf_counter()
    a, b = queries[i], queries[j]
    row = dict(source=i, target=j, solver={}, status="failed")
    if a["status"] != "ok" or b["status"] != "ok":
        row["reason"] = "Missing assignment"
    else:
        try:
            # Even diagonal pairs and direct sources enter a fresh Newton solve.
            h = b["h"]
            opt, grad, hess = num.project(theta, h, a["z"], b["r"], settings, cfg, row["solver"])
            diag = plant.diagnostics(theta, h, opt, cfg["rank_rtol"])
            row.update(optimum=opt, **diag)
            if diag["endpoint_inf"] > cfg["endpoint_atol"] or diag["rank"] != 6:
                raise num.Unresolved("Fresh endpoint or rank failed")
            row.update(
                num.excess(theta, h, a["z"], b["r"], opt, grad, hess, settings, cfg, compare)
            )
            d = h - a["h"]
            dropped = d[:2] @ d[:2] + 2 * (d[2:4] @ d[2:4])
            raw = row["raw_reduced"] + dropped
            forward = np.sum((a["states"][:-1] - b["states"][:-1]) ** 2) + np.sum(
                (a["commands"] - b["commands"]) ** 2
            )
            row.update(
                raw_squared=raw,
                fresh_squared=row["fresh_reduced"] + dropped,
                forward_discrepancy=forward - raw,
            )
        except FAILURES as exc:
            row.update(status="failed", reason=str(exc))
    row["seconds"] = perf_counter() - started
    return row


def summarize(queries, pairs, eps, cfg):
    expected = list(product(range(16), repeat=2))
    if len(queries) != 16 or [(p["source"], p["target"]) for p in pairs] != expected:
        raise ValueError("Missing or repeated arm queries or directed pairs")
    counts = dict(Counter(p["status"] for p in pairs))
    query_failures = Counter(q.get("reason", "unspecified") for q in queries if q["status"] != "ok")
    pair_failures = Counter(
        p.get("reason", "unspecified") for p in pairs if p["status"] == "failed"
    )
    summary = dict(
        pairs=len(pairs),
        pair_status=counts,
        status="incomplete",
        failed_queries=sum(query_failures.values()),
        query_failure_reasons=dict(query_failures),
        pair_failure_reasons=dict(pair_failures),
        eerd=None,
    )
    if query_failures or pair_failures:
        return summary

    def mean(k):
        return math.fsum(p[k] for p in pairs) / len(pairs)

    values = np.asarray([p["excess"] for p in pairs]).reshape(16, 16)
    sym = (values + values.T) / 2
    measured = mean("excess")
    abs_linear = math.fsum(abs(p["linear_term"]) for p in pairs) / len(pairs)
    linear_energy = mean("stationarity_energy")
    relative = (abs_linear + linear_energy) / measured if measured > 0 else None
    status = "resolved"
    if (
        measured <= 0
        or relative > cfg["cell_linear_rtol"]
        or not math.isclose(measured, float(sym.mean()), rel_tol=8 * num.EPS)
        or np.any(values.diagonal() != 0)
        or any(counts.get(k) for k in ("invalid_excess", "quadrature", "subtraction"))
    ):
        status = "unresolved"
    summary.update(
        status=status,
        eerd=measured,
        quartic=measured / eps**4,
        sixth=measured / eps**6,
        symmetrized=sym.mean(),
        diagonal_max=values.diagonal().max(),
        mean_linear=mean("linear_term"),
        mean_abs_linear=abs_linear,
        mean_stationarity_energy=linear_energy,
        uncertainty_ratio=relative,
        max_linear_ratio=max((p["linear_ratio"] or 0.0) for p in pairs),
        checked_naive=sum(p["naive_resolved"] for p in pairs),
        mean_naive=mean("naive"),
        mean_raw_squared=mean("raw_squared"),
        mean_fresh_squared=mean("fresh_squared"),
        mean_raw_distance=math.fsum(math.sqrt(p["raw_squared"]) for p in pairs) / len(pairs),
        max_forward_error=max(abs(p["forward_discrepancy"]) for p in pairs),
        max_endpoint=max(row["endpoint_inf"] for row in queries + pairs),
        min_endpoint_rank=min(row["rank"] for row in queries + pairs),
        max_first_order_error=max(q["first_order_error"] for q in queries),
        max_prefix_linear_error=max(np.linalg.norm(q["prefix_linear_error"]) for q in queries),
        max_odd_error=max((q.get("odd_error", 0.0) for q in queries), default=0.0),
        min_hessian_eigenvalue=min(
            p["solver"]["min_eig"] for p in queries + pairs if "min_eig" in p["solver"]
        ),
    )
    if pairs[0]["higher"] is not None:
        summary["higher_quadrature"] = mean("higher")
        summary["quadrature_change"] = mean("higher") - measured
    return summary


def measure(cfg, elbow, beta, eps, method, waypoint=None, tighter=False):
    """One exact 16 x 16 cell, with every query and solver trace."""
    if method not in METHODS:
        raise ValueError(method)
    theta = ANGLES[elbow]
    settings = cfg["tighter" if tighter else "solver"]
    x, mean = theory.distribution(beta)
    factor = waypoint if waypoint is not None else (1.0 if method == "mean" else 0.0)
    via = factor * eps * mean
    compare = not tighter and eps in cfg["refine_scales"]
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        queries = [_assignment(theta, eps * point, via, method, settings, cfg) for point in x]
        for i, row in enumerate(queries):
            row.update(id=i, X=x[i], signs=x[i] - mean, probability=1 / 16)
        pairs = [
            _pair(theta, queries, i, j, settings, cfg, compare)
            for i, j in product(range(16), repeat=2)
        ]
        summary = summarize(queries, pairs, eps, cfg)
    summary.update(
        elbow=elbow,
        theta=theta,
        beta=beta,
        epsilon=eps,
        method=method,
        waypoint=waypoint,
        tighter=tighter,
    )
    return dict(summary=summary, queries=queries, pairs=pairs)


def _cached_cell(cfg, out, spec):
    """Resume only intact, complete, same-config shards inside the parent run."""
    token = digest((cfg, spec))
    path = out / "cells" / (token + ".json")
    if path.exists():
        saved = read_json(path)
        if saved["token"] != token or digest(saved["data"]) != saved["digest"]:
            raise ValueError(f"Corrupt arm cell, move it aside and resume: {path}")
        return saved["data"]
    data = measure(cfg, **spec)
    write_json(path, dict(token=token, data=data, digest=digest(data)))
    return data


def _compare(main, tight, cfg):
    a, b = main["summary"], tight["summary"]
    if a["status"] != "resolved" or b["status"] != "resolved":
        return dict(refinement="unavailable")
    relative = abs(a["eerd"] - b["eerd"]) / a["eerd"]
    return dict(
        refinement="ok" if relative <= cfg["refine_rtol"] else "disagreement",
        refined_eerd=b["eerd"],
        refined_relative=relative,
        refined_max_pair_change=max(
            abs(x["excess"] - y["excess"]) for x, y in zip(main["pairs"], tight["pairs"])
        ),
        refined_max_fiber_change=max(
            np.linalg.norm(np.subtract(x["r"], y["r"]))
            for x, y in zip(main["queries"], tight["queries"])
        ),
    )


def _specs(cfg):
    if cfg["mode"] == "main":
        for elbow, beta, eps, method in product(ANGLES, (0, 1), cfg["scales"], METHODS):
            yield dict(elbow=elbow, beta=beta, eps=eps, method=method)
    else:
        for eps, waypoint in product(cfg["waypoint_scales"], cfg["waypoints"]):
            yield dict(elbow="bent", beta=1, eps=eps, method="mean", waypoint=waypoint)


def run_study(cfg: dict, out: Path):
    validate(cfg)
    if cfg["mode"] == "scalar":
        from .scalar import run_scalar

        return run_scalar(cfg, out)
    rows, flags = [], []
    anchor = {elbow: theory.anchor(theta) for elbow, theta in ANGLES.items()}
    predictions = {
        elbow: [theory.predict(tensors, beta) for beta in (0, 1)]
        for elbow, tensors in anchor.items()
    }
    write_json(out / "anchor.json", anchor)
    straight = {}
    for spec in _specs(cfg):
        cell = _cached_cell(cfg, out, spec)
        row = dict(cell["summary"], cell_id=digest((cfg, spec)))
        pred = predictions[row["elbow"]][row["beta"]]
        row["prediction"] = (
            theory.waypoint_limit(pred, row["waypoint"])
            if cfg["mode"] == "waypoint"
            else pred[row["method"]]
        )
        if cfg["mode"] == "main" and spec["eps"] in cfg["refine_scales"]:
            refined = dict(spec, tighter=True)
            test = _cached_cell(cfg, out, refined)
            row.update(_compare(cell, test, cfg), refinement_id=digest((cfg, refined)))
            if row["refinement"] != "ok":
                flags.append(f"{spec} refinement {row['refinement']}")
                if row["status"] == "resolved":
                    row["status"] = "unresolved"
        if row["beta"] == 0 and row["status"] == "resolved":
            key = row["elbow"], row["epsilon"]
            coords = np.asarray([q["r"] for q in cell["queries"]])
            if row["method"] == "straight":
                straight[key] = (coords, row["eerd"])
            elif row["method"] == "mean" and key in straight:
                r, eerd = straight[key]
                row["centered_r_diff"] = np.max(np.abs(coords - r))
                row["centered_eerd_diff"] = row["eerd"] - eerd
                if row["centered_r_diff"] or row["centered_eerd_diff"]:
                    flags.append(f"{spec} centered lifts disagree")
                    row["status"] = "unresolved"
        if row["status"] != "resolved":
            detail = f"{spec} {row['status']} {row['pair_status']}"
            if row["status"] == "incomplete":
                detail += (
                    f" assignments={row['query_failure_reasons']}"
                    f" pairs={row['pair_failure_reasons']}"
                )
            flags.append(detail)
        elif row["pair_status"].get("stationarity"):
            flags.append(f"{spec} individual stationarity warnings {row['pair_status']}")
        rows.append(row)
        print(f"{len(rows)} {spec} {row['status']}", flush=True)

    write_csv(out / "diagnostics.csv", rows)
    write_text(
        out / "failures.txt",
        "\n".join(flags or ["No failed cells or stationarity warnings."]) + "\n",
    )
    write_json(
        out / "summary.json",
        dict(
            mode=cfg["mode"],
            cfg=cfg,
            units="joint deviations in rad, commands dt² torque",
            weights="W_j = I_8, j = 0,...,3. No time averaging",
            predictions=predictions,
            rows=rows,
            flags=flags,
            cells=len(rows),
            directed_entries=sum(row["pairs"] for row in rows),
        ),
    )
