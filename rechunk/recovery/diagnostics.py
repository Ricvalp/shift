"""Physical-unit errors and paired changes under the exact and learned maps."""

import numpy as np

from ..geometry.linear import checked
from .transport import sensitivities


def derivative_error(model, truth, x, u):
    """Jacobian of the endpoint along each model's *own* open-loop path."""

    def endpoint(dyn):
        path = dyn.path(x, u)
        d = len(x)
        mat = sensitivities(*dyn.jac(path[:-1], u))[-1, :, d:]
        return checked(mat * dyn.limit / dyn.scale[:, None])

    estimated, actual = endpoint(model), endpoint(truth)
    norm = float(np.linalg.norm(actual))
    err = float(np.linalg.norm(estimated - actual))
    stats = dict(jac_error=err, jac_true=norm, jac_relative=err / norm if norm > 1e-12 else None)
    if model.angle == 4:
        # Exact pusher translation can conceal a completely incorrect T response.
        n = float(np.linalg.norm(actual[2:]))
        e = float(np.linalg.norm(estimated[2:] - actual[2:]))
        stats.update(
            object_jac_true=n, object_jac_error=e, object_jac_relative=e / n if n > 1e-12 else None
        )
    return stats


def validation(task, data, model, truth, horizons, n, seed, out, logger):
    """Same held-out windows per task across runs, inclusive of the last legal window."""
    from ..io import write_csv
    from . import pushing

    x, u = data["val_x"], data["val_u"]
    if x.shape[:2] != (len(u), u.shape[1] + 1):
        raise ValueError("Held-out trajectories must be continuous")
    a, b = np.indices((len(u), u.shape[1]))
    a, b = a.ravel(), b.ravel()
    from . import pendulum

    rows = []
    for h in sorted(set(horizons) | {1}):
        possible = np.flatnonzero(b <= u.shape[1] - h)
        if not len(possible):
            raise ValueError("Horizon exceeds validation trajectory")
        rng = np.random.default_rng(seed)
        ids = possible if h == 1 else rng.choice(possible, min(n, len(possible)), replace=False)
        i, t = a[ids], b[ids]
        offs = t[:, None] + np.arange(h)
        U = u[i[:, None], offs]
        X = x[i[:, None], t[:, None] + np.arange(h + 1)]
        preds = np.concatenate(
            [model.path(X[j : j + 256, 0], U[j : j + 256]) for j in range(0, len(ids), 256)]
        )
        diff = model.residual(preds[:, -1], X[:, -1])
        metrics = dict(error=np.linalg.norm(diff, axis=-1), angle_rad=np.abs(diff[:, model.angle]))
        groups = {"all": np.ones(len(ids), bool)}
        if task == "pushing":
            metrics["object_m"] = np.linalg.norm((preds[:, -1] - X[:, -1])[:, 2:4], axis=1)
            contact = pushing.contact(X).any(1)
            groups.update(contact=contact, free=~contact)
        else:
            metrics["omega_rad_s"] = abs(preds[:, -1, 1] - X[:, -1, 1])
        for group, mask in groups.items():
            row = dict(horizon=h, group=group, windows=int(mask.sum()))
            if row["windows"]:
                for k, v in metrics.items():
                    row[k + "_q50"], row[k + "_q95"] = np.quantile(v[mask], [0.5, 0.95])
                    row[k + "_mean"] = v[mask].mean()
                sel = np.flatnonzero(mask)
                sel = rng.choice(sel, min(len(sel), n, 16), replace=False)
                deriv = [derivative_error(model, truth, X[j, 0], U[j]) for j in sel]
                for k in deriv[0]:
                    vals = [d[k] for d in deriv if d[k] is not None]
                    row[k + "_mean"] = float(np.mean(vals)) if vals else None
                row["jac_windows"] = len(sel)
            rows.append(row)
            logger.metrics(f"validation/{group}/h{h}", row)
    write_csv(out / "validation.csv", rows)
    # Forecast from the identical held-out start under the recorded commands.
    # Reset neither predictor nor ground truth between video frames.
    T = min(len(u[0]), 150 if task == "pendulum" else pushing.STEPS)
    logger.movie(
        "held-out",
        {"Predicted": model.path(x[0, 0], u[0, :T]), "Realized": x[0, : T + 1]},
        goal=data.get("goal"),
        comparison=("Predicted", "Realized"),
        dt=pendulum.DT if task == "pendulum" else pushing.DT,
    )


def compare(model, truth, x_pred, x_real, reference, u_ref, u, handoff):
    """Endpoints and signed handoff improvements using common applied controls."""
    predicted = model.path(x_pred, u)
    realized = truth.path(x_real, u)
    unchanged = truth.path(x_real, u_ref)
    expected = model.path(x_pred, u_ref)
    row = dict(
        query_error=truth.distance(x_pred, x_real), command_change=float(np.linalg.norm(u - u_ref))
    )
    for tag, i in (("handoff", handoff), ("end", len(u))):
        base = truth.distance(unchanged[i], reference[i])
        miss = truth.distance(realized[i], reference[i])
        diff = truth.residual(realized[i], unchanged[i])
        estimate = model.residual(predicted[i], expected[i])
        row.update(
            {
                tag + "_unchanged": base,
                tag + "_error": miss,
                tag + "_benefit": base - miss,
                tag + "_prediction_error": truth.distance(predicted[i], realized[i]),
                tag + "_response_error": truth.distance(
                    predicted[i] - expected[i], realized[i] - unchanged[i]
                ),
                tag + "_response_norm": np.linalg.norm(diff),
                tag + "_predicted_response_norm": np.linalg.norm(estimate),
            }
        )
    return row, dict(Expert=reference, Unchanged=unchanged, Predicted=predicted, Realized=realized)


def aggregated(records, keys, values):
    groups = {}
    for row in records:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for key, rows in groups.items():
        out = dict(zip(keys, key))
        out["attempts"] = len(rows)
        for k in values:
            data = [r[k] for r in rows if r.get(k) is not None]
            out[k + "_n"] = len(data)
            out[k] = float(np.mean(data)) if data else None
            if data and type(data[0]) not in (bool, np.bool_):
                out[k + "_median"] = float(np.median(data))
        yield out


def rejection_counts(rows, out, logger):
    """Keep infeasibility, failure to converge and rejection distinct."""
    from collections import Counter

    from ..io import write_csv

    counts = Counter((r["method"], r["reason"]) for r in rows)
    write_csv(
        out / "reasons.csv",
        [dict(method=m, reason=k, count=n) for (m, k), n in sorted(counts.items())],
    )
    for method in sorted({m for m, k in counts}):
        logger.metrics("attempts/" + method, {k: n for (m, k), n in counts.items() if m == method})
