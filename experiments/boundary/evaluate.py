"""Generate proposals on one window. This module never reads oracle output."""

from time import perf_counter

import numpy as np

from rechunk.geometry import Options
from rechunk.geometry.linear import Failure, checked
from rechunk.recovery import pendulum as plant
from rechunk.recovery import swing
from rechunk.recovery.transport import dynamics

NUMERIC = (Failure, FloatingPointError, np.linalg.LinAlgError, OverflowError)


def fields(s, h):
    return dict(
        start=s["start"],
        anchor=s["anchor"],
        episode_id=s["episode_id"],
        time=s["time"],
        radius=s["radius"],
        direction=s["direction"],
        redraws=s["redraws"],
        horizon=h,
        phase=s["phase"],
        eligible=s["eligible"],
    )


def decompose(true, pred, true_expert, pred_expert, recorded, target):
    """Use one unwrapped local chart. Retain the representative offset separately."""
    scale = plant.STATE_SCALE
    model_res = (pred - target) / scale
    error = (true - pred) / scale
    nominal = (true_expert - pred_expert) / scale
    offset = (true_expert - recorded) / scale
    physical = (true - recorded) / scale
    target_shift = (target - pred_expert) / scale
    recomposed = model_res + error - nominal + offset + target_shift
    gap = float(np.max(abs(recomposed - physical)))
    if not np.isfinite(gap) or gap > 1e-11:
        raise ArithmeticError("Inconsistent local endpoint decomposition")
    return dict(
        model_residual=model_res,
        D_err=error,
        D_err_expert=nominal,
        recorded_offset=offset,
        target_shift=target_shift,
        representative_offset=(target - recorded) / scale,
        physical_residual=physical,
        identity_error=gap,
        winding_change=int(np.rint(physical[0] / (2 * np.pi))),
        prediction_winding=int(np.rint(model_res[0] / (2 * np.pi))),
    )


def judge(row, u, q, x, U, model, truth, nominal, true_nominal, target, eta, env, C, K):
    row.update(model_valid=False, valid=None, solver_ok=u is not None, reason=row["solver_reason"])
    if u is None:
        return
    u = checked(np.asarray(u, dtype=float))
    if u.shape != U.shape:
        raise ValueError(f"Bad proposal shape {u.shape} vs {U.shape}")
    peak = float(np.max(abs(u)))
    row.update(actions=u, peak=peak, slack=C - peak, command_change=np.linalg.norm(u - U))
    if peak > C:
        row.update(reason="bounds", valid=False)
        return
    pred = model.path(q, u)
    miss = model.distance(pred[-1], target)
    inside = abs(pred[:, 1]).max() <= env
    row.update(
        model_miss=miss,
        model_max_speed=abs(pred[:, 1]).max(),
        predicted=pred,
        model_valid=bool(miss <= eta and inside),
        reason="model_envelope" if not inside else "model_miss" if miss > eta else "ok",
    )
    # No physical observation enters acceptance.
    actual = truth.path(q, u)
    base = truth.path(q, U)
    row.update(
        actual=actual,
        unchanged=base,
        max_speed=abs(actual[:, 1]).max(),
        **decompose(actual[-1], pred[-1], true_nominal, nominal, x[-1], target),
    )
    for label, t in (("handoff", min(len(U), K)), ("end", len(U))):
        err = truth.distance(actual[t], x[t])
        base_err = truth.distance(base[t], x[t])
        row.update(
            {
                f"{label}_error": err,
                f"{label}_unchanged": base_err,
                f"{label}_benefit": base_err - err,
                f"{label}_prediction_error": truth.distance(pred[t], actual[t]),
            }
        )
    row["fixed_error"] = np.linalg.norm(row["physical_residual"])
    fine = plant.refined(q, u)
    inside = max(abs(fine[:, 1]).max(), row["max_speed"]) <= env
    refined = truth.distance(fine[-1], x[-1])
    row.update(
        refined_miss=refined,
        refined_max_speed=abs(fine[:, 1]).max(),
        envelope_ok=inside,
        valid=bool(inside and max(refined, row["end_error"]) <= eta),
    )
    row["audit_reason"] = "ok" if row["valid"] else "speed" if not inside else "endpoint"


def choose(rows):
    """One row per (query,horizon,method), always independent of truth."""
    if sorted(r["restart"] for r in rows) != list(range(len(rows))):
        raise ValueError("Missing or repeated restart")
    rows = sorted(rows, key=lambda r: r["restart"])
    return next((r for r in rows if r["model_valid"]), rows[0])


def proposals(w, q, U, names, ref, cfg, j, target):
    for name in names:
        start = perf_counter()
        if name == "unchanged":
            yield name, 0, U, "ok", dict(seconds=0.0)
        elif name == "shooting":
            try:
                vs, it = swing.shooting(w.dyn, q, U, target, cfg, j)
                diag = dict(
                    iterations=it,
                    model_calls=(it + 1) * len(U),
                    derivative_calls=it * len(U),
                    batch=cfg["restarts"],
                    seconds=perf_counter() - start,
                )
                reason = "ok"
            except NUMERIC as exc:
                vs = [None] * cfg["restarts"]
                reason = type(exc).__name__
                diag = dict(detail=str(exc), seconds=perf_counter() - start)
            for restart, v in enumerate(vs):
                yield name, restart, v, reason, diag if restart == 0 else {"cost_on_restart": 0}
        else:
            result = w.correct(
                q,
                "constrained" if name == "constrained_half" else name,
                ref if name in ("shared", "shared_direct", "combined") else None,
                refinement=2 if name == "constrained_half" else 1,
            )
            yield name, 0, result.u, result.reason, result.diagnostics


def teacher(meta, bank, spec, data, starts, hs, stage, names):
    from .methods import Window, model

    cfg = meta["cfg"]
    opt = Options(**cfg["solver"])
    dyn = model(spec.C, spec.gravity_offset)
    truth = dynamics(plant)
    i, t = starts[0]["episode"], starts[0]["time"]
    for h in hs:
        x = data["x"][i, t : t + h + 1]
        U = data["u"][i, t : t + h]
        w = Window(dyn, x[0], U, x[-1] if spec.protocol == "recorded" else None, spec.S, opt)
        target = x[-1] if spec.protocol == "recorded" and not spec.gravity_offset else w.target
        true_nominal = truth.path(x[0], U)[-1]
        diag = w.diagnostics()
        ref = None
        if set(names) & {"shared", "combined", "shared_direct"}:
            ref = w.reference(bank["tau"] * meta["max_radius_tau"])
        yield dict(
            kind="window",
            anchor=starts[0]["anchor"],
            horizon=h,
            episode_id=starts[0]["episode_id"],
            time=t,
            expert=U,
            expert_states=x,
            target=target,
            nominal=w.nominal,
            diagnostics=diag,
            reference=ref,
            labels=len(starts),
            saturated=int((abs(U) >= spec.D).sum()),
        )
        for s in starts:
            q = np.asarray(s["query"])
            common = fields(s, h)
            if stage == "directions":
                yield dict(
                    kind="direction", **common, **w.direction(q, include_penalties=spec.D == 3)
                )
                continue
            seen = set()
            for name, j, u, reason, details in proposals(
                w, q, U, names, ref, cfg, s["start"], target
            ):
                row = dict(
                    kind="proposal",
                    **common,
                    method=name,
                    restart=j,
                    solver_reason=reason,
                    diagnostics=details,
                    query=q,
                    target=target,
                    recorded=x[-1],
                )
                begin = perf_counter()
                try:
                    judge(
                        row,
                        u,
                        q,
                        x,
                        U,
                        dyn,
                        truth,
                        w.nominal,
                        true_nominal,
                        target,
                        bank["epsilon"],
                        bank["envelope"],
                        spec.C,
                        cfg["K"],
                    )
                except NUMERIC as exc:
                    row.update(audit_error=f"{type(exc).__name__} {exc}", valid=None)
                    if not row["model_valid"]:
                        row["reason"] = "numerical"
                row.update(
                    first=row["model_valid"] and name not in seen,
                    audit_seconds=perf_counter() - begin,
                )
                if row["first"]:
                    seen.add(name)
                yield row


def physical(meta, bank, spec, data, starts, hs, stage):
    from .oracle import audit, margin, strip_data

    kw = dict(budget=meta["oracle_budget"], equality_tol=meta["equality_tol"])
    for h in hs:
        for s in starts:
            q = np.asarray(s["query"])
            target = data["x"][s["episode"], s["time"] + h]
            row = dict(kind=stage, **fields(s, h), query=q, target=target)
            if stage == "oracle":
                row["result"] = audit(q, target, h, spec.C, bank["epsilon"], bank["envelope"], **kw)
                if (
                    s["anchor"] == bank["focus"][0]
                    and s["start"] == starts[0]["start"]
                    and h in (32, 64)
                ):
                    row["strip"] = strip_data(q, target, h, spec.C)
            else:
                row["result"] = margin(q, target, h, **kw)
            yield row


def failed_paths(rows, meta, bank, spec):
    from .oracle import audit

    cache = {}
    for row in rows:
        if (
            row["kind"] != "proposal"
            or (row["solver_ok"] and not row["diagnostics"].get("prior_attempts"))
            or row["method"] in ("direct", "shared_direct", "shooting", "unchanged")
        ):
            continue
        d = row["diagnostics"]
        points = [("final", 1.0, row["query"], row["target"])]
        if d.get("failed_query") is not None and d.get("failed_target") is not None:
            points.append(
                ("intermediate", d.get("failed_s"), d["failed_query"], d["failed_target"])
            )
        for i, trial in enumerate(d.get("prior_attempts", [])):
            if trial.get("failed_query") is not None and trial.get("failed_target") is not None:
                points.append(
                    (
                        f"previous-{i}",
                        trial.get("failed_s"),
                        trial["failed_query"],
                        trial["failed_target"],
                    )
                )
        for location, s, q, target in points:
            key = row["horizon"], tuple(q), tuple(target)
            cached = key in cache
            if not cached:
                cache[key] = audit(
                    np.asarray(q),
                    np.asarray(target),
                    key[0],
                    spec.C,
                    bank["epsilon"],
                    bank["envelope"],
                    budget=meta["oracle_budget"],
                    equality_tol=meta["equality_tol"],
                )
            yield dict(
                kind="path",
                start=row["start"],
                horizon=key[0],
                method=row["method"],
                location=location,
                s=s,
                query=q,
                target=target,
                cached=cached,
                result=cache[key],
            )


def policy(raw, C, P):
    """Cap only deployment actions. Prefix torque is never remapped to P."""
    limit = min(C, P)
    return lambda x: np.clip(checked(raw(x)), -limit, limit)


def load_policy(cfg, path):
    import torch

    from rechunk.recovery.pendulum_learning import _embed

    torch.set_num_threads(1)
    net = plant.load(cfg, "bc", path).net

    @torch.no_grad()
    def raw(x):
        return net.predict(_embed(torch.from_numpy(np.array(x, dtype=float, copy=True)))).numpy()

    return raw


def utility(rows, meta, spec, raw):
    from collections import defaultdict
    from dataclasses import replace

    dyn = replace(dynamics(plant), limit=spec.C)
    bc = policy(raw, spec.C, meta["P"])
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "proposal":
            groups[r["start"]].append(r)
    for j, rr in groups.items():
        steps = meta["cfg"]["frames"] - rr[0]["time"]
        legal = [r for r in rr if r.get("peak", np.inf) <= spec.C]
        prefixes = [np.zeros((0, 1))] + [np.asarray(r["actions"]) for r in legal]
        counts, holds = swing.branches(dyn, bc, np.asarray(rr[0]["query"]), prefixes, steps)
        for k, r in enumerate(legal, 1):
            yield dict(
                kind="utility",
                start=j,
                method=r["method"],
                horizon=r["horizon"],
                restart=r["restart"],
                delta=int(counts[k] - counts[0]),
                occupancy=counts[k] / steps,
                base_occupancy=counts[0] / steps,
                hold=bool(holds[k]) if steps >= 100 else None,
                base_hold=bool(holds[0]) if steps >= 100 else None,
                P=meta["P"],
                effective_P=min(spec.C, meta["P"]),
                policy_capped=spec.C < meta["P"],
            )
