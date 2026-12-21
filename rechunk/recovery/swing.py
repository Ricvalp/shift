"""Matched finite-horizon swing-up corrections, with true replay separated from selection."""

from functools import partial

import numpy as np
from scipy.spatial import cKDTree

from ..artifacts import Journal
from ..geometry.linear import Failure, checked
from ..geometry.options import Options
from ..io import write_csv, write_json
from . import pendulum as plant
from .diagnostics import aggregated, compare, derivative_error, rejection_counts
from .transport import correct, dynamics


def cases(data, cfg):
    scale = plant.STATE_SCALE
    train = data["x"].reshape(-1, 2) / scale
    val = data["val_x"].reshape(-1, 2) / scale

    # Compute nearest distances on S1 x R, exactly including the branch cut.
    def wrap(p):
        p = p.copy()
        p[:, 0] %= 2 * np.pi
        return p

    tree = cKDTree(np.concatenate([wrap(train) + [j * 2 * np.pi, 0] for j in (-1, 0, 1)]))
    tau = float(np.quantile(tree.query(wrap(val))[0], 0.95))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Degenerate Pendulum demonstration spacing")
    envelope = 1.5 * float(abs(data["x"][:, :, 1]).max())
    last = data["x"].shape[1] - max(cfg["horizons"])
    bank = len(data["x"]) * last
    # Prefix of a single bank for all WM cells. Same random streams as the published design.
    order = np.random.default_rng([171, 2, 1]).choice(
        bank, max(cfg.get("draw_anchors", cfg["anchors"]), min(50, bank)), replace=False
    )
    starts = []
    for a, index in enumerate(order[: cfg["anchors"]]):
        i, t = divmod(int(index), last)
        for radius in cfg["radii"]:
            for direction in range(cfg["directions"]):
                j = len(starts)
                g = np.random.default_rng([171, 2, 1, j])
                for redraw in range(101):
                    v = g.normal(size=2)
                    q = data["x"][i, t] + v / np.linalg.norm(v) * scale * radius * tau
                    if abs(q[1]) <= envelope:
                        break
                else:
                    raise ValueError("Could not draw a state inside the angular velocity envelope")
                certificate = plant.one_step(q, data["x"][i, t + 1], 0.1 * tau, envelope)
                starts.append(
                    dict(
                        **certificate,
                        start=j,
                        anchor=a,
                        episode=i,
                        episode_id=int(data["train_ids"][i]),
                        time=t,
                        query=q.tolist(),
                        radius=radius,
                        direction=direction,
                        redraws=redraw,
                    )
                )
    return dict(tau=tau, epsilon=0.1 * tau, envelope=envelope, starts=starts)


def shooting(model, x0, demo, target, cfg, index):
    """Bounded LM shooting. Work in residual space with exact discrete Jacobians.

    SVD of the thin endpoint derivative avoids normal equations for 64 actions.
    Restart order does not depend on either estimated or measured validity.
    """
    n = len(demo)
    starts = [np.zeros_like(demo), demo]
    for k in range(2, cfg["restarts"]):
        g = np.random.default_rng([171, 3, 1, index, n, k])
        starts.append(g.uniform(-model.limit, model.limit, demo.shape))
    v = np.arctanh(
        np.clip(np.stack(starts[: cfg["restarts"]]) / model.limit, -1 + 1e-12, 1 - 1e-12)
    )
    damping = np.full(len(v), 1e-3)

    def forward(y):
        path = model.path(x0, model.limit * np.tanh(y))
        return path, model.residual(path[:, -1], target)

    X, r = forward(v)
    for it in range(cfg["lm_steps"]):
        # Tangents of every physical step, then one adjoint sweep per endpoint coordinate.
        actions = np.tanh(v)
        A, B = model.jac(X[:, :-1].reshape(-1, 2), actions.reshape(-1, 1) * model.limit)
        A = A.reshape(-1, n, 2, 2)
        B = B.reshape(-1, n, 2, 1)
        p = np.broadcast_to(np.diag(1 / model.scale), (len(v), 2, 2))
        D = np.empty((len(v), 2, n))
        for t in reversed(range(n)):
            D[:, :, t] = (p @ B[:, t])[:, :, 0]
            p = p @ A[:, t]
        D *= model.limit * (1 - actions[:, :, 0] ** 2)[:, None, :]
        left, s, vt = np.linalg.svd(checked(D), full_matrices=False)
        gain = s / (s * s + damping[:, None])
        step = vt.transpose(0, 2, 1) @ (
            gain[:, :, None] * (left.transpose(0, 2, 1) @ r[:, :, None])
        )
        trial = v - step
        states, e = forward(trial)
        ok = np.linalg.norm(e, axis=1) < np.linalg.norm(r, axis=1)
        v[ok], X[ok], r[ok] = trial[ok], states[ok], e[ok]
        damping = np.clip(damping * np.where(ok, 0.1, 10.0), 1e-15, 1e15)
        if np.all((np.linalg.norm(r, axis=1) < 1e-10) | (damping >= 1e14)):
            break
    return model.limit * np.tanh(v), it + 1


def branches(dyn, bc, x0, prefixes, steps):
    """Run BC after each variable length prefix, including the empty comparator."""
    n = len(prefixes)
    lengths = np.array([len(p) for p in prefixes])
    padded = np.zeros((n, max(lengths), 1))
    for j, u in enumerate(prefixes):
        padded[j, : len(u)] = u
    x = np.broadcast_to(x0, (n, 2)).copy()
    upright = np.zeros(n, dtype=int)
    hold = np.ones(n, dtype=bool)
    for k in range(steps):
        up = np.cos(x[:, 0]) <= -np.cos(np.deg2rad(8.0))
        upright += up
        if k >= steps - 100:
            hold &= up
        u = np.asarray(bc(x), dtype=np.float64).reshape(n, 1)
        if k < padded.shape[1]:
            u = np.where((k < lengths)[:, None], padded[:, k], u)
        x = checked(dyn.step(x, np.clip(u, -dyn.limit, dyn.limit)))
    return upright, hold


def _attempt(model, truth, q, X, U, v, info, eps, env, k):
    row = info.copy()
    row.update(model_valid=False, valid=False, reason="unavailable")
    if v is None:
        row["reason"] = row.get("solver_reason", "unavailable")
        return row
    if not np.isfinite(v).all() or np.max(np.abs(v)) > model.limit:
        row["reason"] = "bounds"
        return row
    row["actions"] = v.tolist()
    predicted = model.path(q, v)
    model_miss = model.distance(predicted[-1], X[-1])
    inside_model = abs(predicted[:, 1]).max() <= env
    row.update(
        model_miss=model_miss,
        model_envelope_ok=inside_model,
        model_valid=bool(model_miss <= eps and inside_model),
    )
    row["reason"] = (
        "ok" if row["model_valid"] else "model_envelope" if not inside_model else "model_miss"
    )
    try:
        measured, motion = compare(model, truth, q, q, X, U, v, k)
        row.update(measured)
        actual = motion["Realized"]
        refined = plant.refined(q, v)
        refined_miss = truth.distance(refined[-1], X[-1])
        inside = max(abs(actual[:, 1]).max(), abs(refined[:, 1]).max()) <= env
        row.update(
            refined_miss=refined_miss,
            envelope_ok=inside,
            valid=bool(measured["end_error"] <= eps and refined_miss <= eps and inside),
            response_angle_rad=abs(truth.residual(actual[-1], predicted[-1])[0]),
        )
    except (FloatingPointError, Failure, np.linalg.LinAlgError) as exc:
        # Keep the original label and acceptance, report missing physical validity.
        row.update(valid=None, audit_error=type(exc).__name__)
    if row["model_valid"]:
        try:
            row.update(derivative_error(model, truth, q, v))
        except (FloatingPointError, Failure, np.linalg.LinAlgError) as exc:
            row["jac_failure"] = type(exc).__name__
    return row


def evaluate_start(start, bank, data, model, checks, bc, cfg):
    i, t = start["episode"], start["time"]
    q = np.array(start["query"])
    truth = dynamics(plant)
    opt = Options(**cfg["solver"])
    rows = []
    for h in cfg["horizons"]:
        X = data["x"][i, t : t + h + 1]
        U = data["u"][i, t : t + h]
        # Same physical target for every solver, including the learned-model lift.
        target = X[-1]
        meta = dict(
            start=start["start"],
            radius=start["radius"],
            horizon=h,
            one_step=start["one_step_status"],
        )
        candidates = [(U, dict(meta, method="unchanged", restart=0))]
        try:
            vs, it = shooting(model, q, U, target, cfg, start["start"])
            candidates.extend(
                (v, dict(meta, method="shooting", restart=j, iterations=it))
                for j, v in enumerate(vs)
            )
        except (FloatingPointError, np.linalg.LinAlgError, Failure) as exc:
            candidates.extend(
                (None, dict(meta, method="shooting", restart=j, solver_reason=type(exc).__name__))
                for j in range(cfg["restarts"])
            )
        for method in ("direct", "fixed", "lift"):
            result = correct(model, X[0], q, U, method, target=target, options=opt)
            diag = {k: v for k, v in result.diagnostics.items() if k not in ("trace", "spectrum")}
            candidates.append(
                (
                    result.u,
                    dict(
                        meta,
                        method=method,
                        restart=0,
                        solver_reason=result.reason,
                        diagnostics=diag,
                    ),
                )
            )
        for v, info in candidates:
            try:
                row = _attempt(
                    model,
                    truth,
                    q,
                    X,
                    U,
                    v,
                    info,
                    bank["epsilon"],
                    bank["envelope"],
                    min(h, cfg["K"]),
                )
            except (FloatingPointError, Failure, np.linalg.LinAlgError) as exc:
                row = dict(info, model_valid=False, valid=False, reason=type(exc).__name__)
            rows.append(row)
    # Execute physical outcomes even for rejected finite proposals, without allowing
    # those outcomes to affect selection. No teacher is used by the frozen BC.
    playable = [r for r in rows if "actions" in r]
    steps = cfg["frames"] - t

    def audit(dyn, subset):
        return branches(
            dyn, bc, q, [np.zeros((0, 1))] + [np.asarray(r["actions"]) for r in subset], steps
        )

    physical, hold = audit(truth, playable)
    for j, r in enumerate(playable, 1):
        r.update(
            delta=int(physical[j] - physical[0]),
            occupancy=float(physical[j] / steps),
            hold=bool(hold[j]) if steps >= 100 else None,
            base_occupancy=float(physical[0] / steps),
        )
    accepted = [r for r in rows if r["model_valid"]]
    if accepted and checks:
        estimates = []
        for check in checks:
            try:
                u, _ = audit(check, accepted)
            except (FloatingPointError, Failure) as exc:
                for r in accepted:
                    r["check_failure"] = type(exc).__name__
                break
            estimates.append(u[1:] - u[0])
        if len(estimates) == len(checks):
            for r, v in zip(accepted, np.asarray(estimates).T, strict=True):
                r.update(delta_checks=v.tolist(), delta_min=int(v.min()))
    seen = set()
    selected = set()
    for r in rows:
        key = (r["method"], r["horizon"])
        r["first"] = bool(r["model_valid"] and key not in seen)
        if r["first"]:
            seen.add(key)
        r["selected"] = (
            bool(r["model_valid"] and r.get("delta_min", 0) > 0 and r["method"] not in selected)
            if checks
            else None
        )
        if r["selected"]:
            selected.add(r["method"])
        r["correct"] = (
            bool(r["valid"] and r.get("delta", 0) > 0) if r["valid"] is not None else None
        )
        r["helped"] = bool(r["model_valid"] and r["correct"])
        r["valid_given_model"] = r["valid"] if r["model_valid"] else None
        r["prediction_given_model"] = r.get("end_prediction_error") if r["model_valid"] else None
        r["operational_gain"] = r.get("delta", 0) if r["model_valid"] else 0
        r["benefit_given_model"] = r.get("delta") if r["model_valid"] else None
    return rows


def predecessor(model, truth, x, u, eps, seed):
    """One-step CCIL-style label. This synthetic input is outside the start bank."""
    from scipy.optimize import root

    rng = np.random.default_rng(seed)
    disturbed = np.clip(
        u + rng.normal(0, 0.1 * model.limit, size=u.shape), -model.limit, model.limit
    )
    target = model.step(x, u)
    ans = root(
        lambda z: model.residual(model.step(z, disturbed), target),
        x,
        jac=lambda z: model.jac(z, disturbed)[0] / model.scale[:, None],
    )
    gap = model.distance(model.step(ans.x, disturbed), target)
    miss = truth.distance(truth.step(ans.x, disturbed), truth.step(x, u))
    solved = bool(ans.success and gap <= 1e-7 and np.any(disturbed != u))
    return dict(
        x=x,
        u=u,
        query=ans.x,
        action=disturbed,
        shift=model.distance(x, ans.x),
        solved=solved,
        model_miss=gap,
        physical_miss=miss,
        physical_valid=bool(miss <= eps) if solved else None,
    )


def first_attempts(rows):
    """One result per start/method/horizon. Never pick a restart on audit quality."""
    groups = {}
    for r in rows:
        key = (r["start"], r["method"], r["horizon"])
        groups.setdefault(key, []).append(r)
    for group in groups.values():
        selected = next((r for r in group if r["first"]), None)
        if selected is not None:
            yield selected
        else:
            row = group[0]
            yield dict(
                start=row["start"],
                radius=row["radius"],
                horizon=row["horizon"],
                method=row["method"],
                one_step=row["one_step"],
                model_valid=False,
                helped=False,
                operational_gain=0,
                reason="no_valid_restart",
            )


def report(rows, out, logger, bank, data, model, cfg):
    rejection_counts(rows, out, logger)
    values = [
        "model_valid",
        "valid_given_model",
        "prediction_given_model",
        "helped",
        "handoff_benefit",
        "end_benefit",
        "end_prediction_error",
        "end_response_error",
        "jac_error",
        "jac_relative",
        "operational_gain",
        "benefit_given_model",
        "base_occupancy",
        "occupancy",
        "hold",
    ]
    first = list(first_attempts(rows))
    summary = list(aggregated(first, ["method", "horizon"], values))
    write_csv(out / "by-radius.csv", aggregated(first, ["method", "radius", "horizon"], values))
    write_csv(out / "all-restarts.csv", aggregated(rows, ["method", "horizon"], values))
    size = cfg["grid_anchors"] * len(cfg["radii"]) * cfg["directions"]
    matched = list(
        aggregated([r for r in first if r["start"] < size], ["method", "horizon"], values)
    )
    write_csv(out / "matched.csv", matched)
    write_csv(out / "summary.csv", summary)
    for tag, group in (("matched", matched), ("correction", summary)):
        for r in group:
            logger.metrics(f"{tag}/{r['method']}/h{r['horizon']}", r)
    write_csv(
        out / "attempts.csv",
        ({k: v for k, v in row.items() if k not in ("actions", "diagnostics")} for row in rows),
    )
    coverage = []
    for method in sorted({r["method"] for r in rows}):
        rr = [r for r in rows if r["method"] == method]
        selected = [r for r in rr if r["selected"]]
        audited = [r for r in selected if r["valid"] is not None]
        recovered = [r for r in rr if r["valid"] and r["model_valid"]]
        result = dict(
            method=method,
            starts=len(bank["starts"]),
            one_step_infeasible=sum(s["one_step_status"] == "infeasible" for s in bank["starts"]),
            expanded_starts=len(
                {
                    r["start"]
                    for r in recovered
                    if r["first"] and r["horizon"] > 1 and r["one_step"] == "infeasible"
                }
            ),
            any_restart_recovered_starts=len({r["start"] for r in recovered}),
            recovered_starts=len({r["start"] for r in recovered if r["first"]}),
            useful_starts=len({r["start"] for r in recovered if r["first"] and r["helped"]}),
            valid_candidates=sum(r["model_valid"] for r in rr),
            failed_replay=sum(r["model_valid"] and r["valid"] is False for r in rr),
            unavailable_audit=sum(r["model_valid"] and r["valid"] is None for r in rr),
            check_failures=sum("check_failure" in r for r in rr),
            selected=len(selected) if rr[0]["selected"] is not None else None,
            audited_selections=len(audited) if rr[0]["selected"] is not None else None,
            correct=sum(r["correct"] for r in audited) if audited else None,
            precision=float(np.mean([r["correct"] for r in audited])) if audited else None,
        )
        coverage.append(result)
        logger.metrics("coverage/" + method, result)
    write_csv(out / "coverage.csv", coverage)
    # Prefer the longest model-accepted block for each method. Never select
    # by physical benefit. Mark rejected forecasts as such.
    for method in ("lift", "shooting", "direct", "fixed"):
        possible = [r for r in rows if r["method"] == method and "actions" in r]
        if not possible:
            continue
        row = min(
            possible, key=lambda r: (not r["model_valid"], -r["horizon"], r["start"], r["restart"])
        )
        a = bank["starts"][row["start"]]
        i, t, q, h = a["episode"], a["time"], np.array(a["query"]), row["horizon"]
        _, tracks = compare(
            model,
            dynamics(plant),
            q,
            q,
            data["x"][i, t : t + h + 1],
            data["u"][i, t : t + h],
            np.array(row["actions"]),
            min(h, cfg["K"]),
        )
        status = "accepted" if row["model_valid"] else "rejected"
        logger.movie(
            f"{method}-{status}-s{a['start']}-h{h}",
            tracks,
            dt=plant.DT,
            comparison=("Predicted", "Realized"),
        )


def _init_worker(context):
    import torch

    global _worker_inputs
    torch.set_num_threads(1)
    _worker_inputs = context


def _start_worker(start):
    return evaluate_start(start, *_worker_inputs)


def start_results(journal, workers, bank, data, model, checks, bc, cfg):
    """Single writer in deterministic order, including interrupted runs."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    pending = [s for s in bank["starts"] if str(s["start"]) not in journal.rows]
    context = (bank, data, model, checks, bc, cfg)
    if workers == 1 or len(pending) < 2:
        for start in bank["starts"]:
            yield start, journal.get(str(start["start"]), partial(evaluate_start, start, *context))
        return
    # Never fork CUDA, BLAS threads or an active W&B connection. The children
    # receive only frozen CPU models, inputs and numerical settings.
    with ProcessPoolExecutor(
        max_workers=min(workers, len(pending)),
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(context,),
    ) as pool:
        it = pool.map(_start_worker, pending, chunksize=1)
        for start in bank["starts"]:
            yield start, journal.get(str(start["start"]), lambda: next(it))


def run(cfg, data, model, checks, bc, out, logger, workers=1):
    bank = cases(data, cfg)
    write_json(out / "bank.json", bank)
    journal = Journal(out / "candidates.jsonl")
    rows = []
    one = []
    for start, rr in start_results(journal, workers, bank, data, model, checks, bc, cfg):
        j = start["start"]
        rows.extend(rr)
        if start["direction"] == 0 and start["radius"] == cfg["radii"][0]:
            i, t = start["episode"], start["time"]
            try:
                label = predecessor(
                    model,
                    dynamics(plant),
                    data["x"][i, t],
                    data["u"][i, t],
                    bank["epsilon"],
                    cfg["data_seed"] + start["anchor"],
                )
            except (FloatingPointError, Failure, np.linalg.LinAlgError) as exc:
                label = dict(solved=False, error=type(exc).__name__)
            one.append(dict(anchor=start["anchor"], **label))
        logger.metrics(
            "progress",
            dict(
                starts=j + 1,
                valid=sum(r["model_valid"] for r in rr),
                helped=sum(bool(r["helped"]) for r in rr),
            ),
        )
        if j == 0 or (j + 1) % 10 == 0:
            print(f"  {j + 1}/{len(bank['starts'])} Pendulum starts", flush=True)
    write_csv(out / "one-step-ccil.csv", one)
    logger.metrics(
        "ccil",
        dict(
            attempts=len(one),
            solved=sum(r["solved"] for r in one),
            valid=sum(bool(r.get("physical_valid")) for r in one),
        ),
    )
    report(rows, out, logger, bank, data, model, cfg)
