"""Validation-only calibration of support and open-loop tolerances."""

import copy

import numpy as np
from scipy.spatial import cKDTree

from ..io import atomic, write_json
from .coordinates import errors, transitions
from .models import frozen, rollout
from .training import dataset, train
from .training_tracking import log_calibration


def support_data(episodes, scale):
    h, u, _ = dataset(episodes, scale, True, 1)
    return np.column_stack((h, u))


def distances(tree, x):
    return np.concatenate(
        [tree.query(x[i : i + 2048], k=5, workers=1)[0][:, -1] for i in range(0, len(x), 2048)]
    )


def calibrate(net, scale, train_eps, valid, cfg, out):
    reference = support_data(train_eps, scale)
    held = support_data(valid, scale)
    dist = distances(cKDTree(reference), held)
    quant = cfg["error_quantile"]
    limits = {"support": np.quantile(dist, 0.99)}
    # Archive arrays for reproducible stratification and re-analysis, no refitting.
    raw = {"validation_d5": dist}
    scores = {}
    single = copy.deepcopy(net).float()
    test = held[:256]
    rollout32 = rollout(single, test[:, :12], test[:, None, 12:])
    rollout64 = rollout(net, test[:, :12], test[:, None, 12:])
    diff = np.max(abs(rollout32 - rollout64))
    if not np.allclose(rollout32, rollout64, atol=2e-5, rtol=2e-5):
        raise ArithmeticError(f"Float64 copy changed outputs: {diff}")
    for length in (1, 4, 12, 16, 20):
        data = []
        for ep in valid:
            item = transitions(ep, length)
            if item is None:
                continue
            h, u, _, t = item
            idx = t[:, None] + np.arange(1, length + 1)
            truth = np.concatenate((ep.obs[idx - 1], ep.obs[idx], u), axis=2)
            predicted = rollout(net, scale.h(h), scale.a(u))[:, 1:]
            e = np.max(abs(predicted - scale.h(truth)), axis=2)
            metrics = errors(scale.h(predicted[:, -1], inv=True), truth[:, -1], scale)
            data.append(
                dict(
                    **metrics,
                    norm_inf=e[:, -1],
                    contact=ep.contact[idx].any(1),
                    t=t,
                    episode=np.full_like(t, ep.id),
                    path=e,
                )
            )
        if not data:
            raise ValueError(f"No complete validation rollouts of length {length}")
        arrays = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
        raw.update({f"{length}_{k}": v for k, v in arrays.items()})
        limits[str(length)] = np.quantile(arrays["norm_inf"], quant)
        if length in (16, 20):
            start = 1 if length == 16 else 12
            limits[f"suffix_{length}"] = np.quantile(arrays["path"][:, start:].max(1), quant)
        scores[length] = {}
        for label, mask in (
            ("all", np.ones_like(arrays["contact"], bool)),
            ("contact", arrays["contact"]),
            ("free", ~arrays["contact"]),
        ):
            metrics = {"n": int(mask.sum())}
            if mask.any():
                metrics["over_limit"] = int((arrays["norm_inf"][mask] > limits[str(length)]).sum())
                for k, v in arrays.items():
                    if k not in ("path", "contact", "episode", "t"):
                        metrics[k] = dict(
                            mean=v[mask].mean(),
                            p95=np.quantile(v[mask], 0.95),
                            rms=np.sqrt(np.mean(v[mask] ** 2)),
                        )
            scores[length][label] = metrics
    with atomic(out / "calibration.npz") as tmp:
        np.savez_compressed(tmp, reference=reference, **raw)
    write_json(
        out / "calibration.json",
        dict(
            limits=limits,
            quantile=quant,
            copy_max_error=diff,
            support_quantile=0.99,
            metric="standardized history Linf, d5 Euclidean",
            counts={"train": len(train_eps), "validation": len(valid)},
            scores=scores,
        ),
    )


def world(cfg, out, key, device, ds, *, tracker=None):
    eps = [ds.episode(i) for i in ds.train]
    valid = [ds.episode(i) for i in ds.val]
    train(cfg, out, key, device, eps, validation=valid, tracker=tracker)
    net, scale = frozen(out / "model.pt", cfg, device, wm=True)
    calibrate(net, scale, eps, valid, cfg, out)
    if tracker is not None:
        tracker.send(log_calibration, out / "calibration.json")
