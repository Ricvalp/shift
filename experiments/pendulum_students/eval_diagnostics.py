"""Diagnostic-only, single-action BC checks on expert and visited states."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rechunk.io import atomic, read_json, write_csv, write_json
from rechunk.recovery import pendulum as plant


def _index(x):
    """Periodic nearest neighbour in the fixed (radians, omega/sqrt(g)) chart."""
    from scipy.spatial import cKDTree

    def scaled(states):
        z = np.asarray(states, dtype=np.float64) / plant.STATE_SCALE
        z[:, 0] %= 2 * np.pi
        return z

    z = scaled(x)
    tree = cKDTree(np.concatenate([z + [2 * np.pi * k, 0] for k in (-1, 0, 1)]))
    return lambda states: tree.query(scaled(states), k=1)[0]


def _predict(policy, x):
    u = np.asarray(policy(x.copy()), dtype=np.float64)
    if u.shape != (len(x), 1) or not np.isfinite(u).all():
        raise ValueError("Expected finite single-action diagnostic predictions")
    return u[:, 0]


def _sensitivity(policy):
    """A local derivative at the upright state is not itself a stability guarantee."""
    x = np.array([np.pi, 0.0])
    equilibrium = _predict(policy, x[None])[0]
    u = float(np.clip(equilibrium, -plant.ACTION_LIMIT, plant.ACTION_LIMIT))
    gradients = []
    rows = []
    A, B = plant.exact_jac(x, [u])
    for h in (1e-4, 1e-5, 1e-6):
        offsets = h * np.eye(2)
        q = np.concatenate((x + offsets, x - offsets))
        values = np.clip(_predict(policy, q), -plant.ACTION_LIMIT, plant.ACTION_LIMIT)
        right, left = (values[:2] - u) / h, (u - values[2:]) / h
        grad = (right + left) / 2
        gradients.append(grad)
        local = A + B @ grad[None]
        eigvals = np.linalg.eigvals(local)
        rows.append(
            {
                "step": h,
                "gain_angle": float(grad[0]),
                "gain_omega": float(grad[1]),
                "gain_angle_left": float(left[0]),
                "gain_angle_right": float(right[0]),
                "gain_omega_left": float(left[1]),
                "gain_omega_right": float(right[1]),
                "slope_mismatch": float(np.max(abs(right - left))),
                "real": eigvals.real.tolist(),
                "imag": eigvals.imag.tolist(),
                "spectral_radius": float(abs(eigvals).max()),
            }
        )
    center = rows[1]
    scale = max(1.0, float(np.max(abs(gradients[1]))))
    disagreement = max(
        float(np.max(np.abs(np.stack(gradients) - gradients[1]))),
        max(r["slope_mismatch"] for r in rows),
    )
    smooth = disagreement <= 2e-3 * scale
    fixed = abs(u) <= 1e-8
    return {
        "upright_bias": u,
        "raw_upright_bias": float(equilibrium),
        "gain_angle": center["gain_angle"],
        "gain_omega": center["gain_omega"],
        "spectral_radius": center["spectral_radius"],
        "gain_disagreement": disagreement,
        "feedback_smooth": smooth,
        "upright_fixed": fixed,
        "linearization_valid": bool(smooth and fixed),
    }, rows


def _coverage(x, y, pred, raw, distances, tau):
    """Training distances are resubstitution checks. Interpret held-out distances separately."""
    top = np.cos(x[:, 0]) <= -np.cos(np.deg2rad(8.0))
    zone = np.abs(x[:, 0] % (2 * np.pi) - np.pi) < 0.1
    covered = distances <= tau
    regions = {
        "all": np.ones(len(x), dtype=bool),
        "near": top,
        "far": ~top,
        "balance": zone & (np.abs(x[:, 1]) <= 0.5),
        "lqr": zone,
        "covered": covered,
        "outside": ~covered,
        "near_covered": top & covered,
        "near_outside": top & ~covered,
    }
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite nearest training-state distance")
    for name, mask in regions.items():
        n = int(mask.sum())
        row = {"region": name, "n": n, "fraction": n / len(x)}
        if n:
            err = pred[mask] - y[mask]
            row.update(
                rmse=float(np.sqrt(np.mean(err**2))),
                raw_rmse=float(np.sqrt(np.mean((raw[mask] - y[mask]) ** 2))),
                bias=float(np.mean(err)),
                mae=float(np.mean(abs(err))),
                abs_p95=float(np.quantile(abs(err), 0.95)),
                expert_saturation=float(np.mean(abs(y[mask]) >= plant.ACTION_LIMIT)),
                saturation=float(np.mean(abs(pred[mask]) >= plant.ACTION_LIMIT)),
                nearest_mean=float(distances[mask].mean()),
                nearest_p95=float(np.quantile(distances[mask], 0.95)),
                outside_fraction=float(np.mean(~covered[mask])),
            )
        yield row


def diagnostics(data_path: Path, bank: Path, out: Path, policy, count: int) -> dict:
    """Compare BC with local expert feedback at every observed decision.

    Teacher-forced rows use recorded actions. Closed-loop rows compare actual
    executed actions against the expert evaluated on the *student's* own visited
    states. The expert is called only offline after completing the student rollout.
    """
    design = read_json(bank / "bank.json")
    evaluation = read_json(out / "evaluation.json")
    if (
        design["split"] != "diagnostic"
        or design["bank_id"] != evaluation["bank_id"]
        or evaluation["H"] != 1
        or evaluation["K"] != 1
    ):
        raise ValueError("Diagnostics require matched diagnostic bank and single-action evaluation")
    with np.load(data_path / "d3.npz", allow_pickle=False) as archive:
        data = {k: archive[k] for k in ("x", "u", "val_x", "val_u", "train_ids", "val_ids")}
    if type(count) is not int or not 1 <= count <= len(data["train_ids"]):
        raise ValueError("Invalid training subset")
    ids = set(map(int, data["train_ids"][:count]))
    nearest = _index(data["x"][:count, :-1].reshape(-1, 2))
    summary, derivatives = _sensitivity(policy)
    summary["train_episodes"] = count
    rows = []
    # Numeric population and case keys keep the archive free of pickled data.
    groups = []
    arrays = []

    def observe(label, x, y, raw, pred, episode, case, time):
        if not len(x):
            return
        if not all(np.isfinite(v).all() for v in (x, y, raw, pred)):
            raise ValueError("Nonfinite values in action diagnostics")
        distance = nearest(x)
        arrays.append(
            {
                "population": np.full(len(x), len(groups), dtype=np.int16),
                "episode": episode,
                "case": case,
                "time": time,
                "x": x,
                "expert": y,
                "raw": raw,
                "applied": pred,
                "nearest": distance,
            }
        )
        groups.append(label)
        for row in _coverage(x, y, pred, raw, distance, design["tau"]):
            rows.append(dict(population=label, **row))
            prefix = label if row["region"] == "all" else f"{label}_{row['region']}"
            for k in ("rmse", "nearest_mean", "outside_fraction"):
                summary[f"{prefix}_{k}"] = row.get(k)

    for label, src, index, demo_ids in [
        ("train", "", slice(0, count), "train_ids"),
        ("unused", "", slice(count, None), "train_ids"),
        ("val", "val_", slice(None), "val_ids"),
    ]:
        episodes = data[demo_ids][index]
        if len(episodes) == 0:
            continue
        x = data[src + "x"][index, :-1].reshape(-1, 2)
        y = data[src + "u"][index].reshape(-1)
        n = data[src + "u"].shape[1]
        raw = _predict(policy, x)
        observe(
            label,
            x,
            y,
            raw,
            np.clip(raw, -plant.ACTION_LIMIT, plant.ACTION_LIMIT),
            np.repeat(episodes, n),
            np.full(len(x), -1, dtype=np.int64),
            np.tile(np.arange(n), len(episodes)),
        )

    # Compare compounding feedback errors against the same held-out episodes
    # under teacher forcing. This is a separate offline policy query on the
    # reference path, never a command used in a student rollout.
    cases = design["cases"]
    expected = [c["steps"] for c in cases]
    with np.load(bank / "paths.npz", allow_pickle=False) as reference:
        offsets = reference["offsets"]
        if not np.array_equal(np.diff(offsets), expected):
            raise ValueError("Reference lengths and frozen diagnostic scenarios differ")
        clean = [c for c in cases if c["role"] == "clean"]
        index = np.repeat([c["case"] for c in clean], [c["steps"] for c in clean])
        time = np.concatenate([np.arange(c["steps"]) for c in clean])
        x = reference["x"][offsets[index] + index + time]
        y = reference["u"][offsets[index] + time, 0]
        raw = _predict(policy, x)
        observe(
            "clean_expert",
            x,
            y,
            raw,
            np.clip(raw, -plant.ACTION_LIMIT, plant.ACTION_LIMIT),
            np.asarray([c["episode"] for c in cases])[index],
            index,
            time,
        )

    with np.load(out / "paths.npz", allow_pickle=False) as paths:
        s = paths["offsets"]
        counts = np.diff(s)
        if not np.array_equal(counts, expected):
            raise ValueError("Trajectory lengths and frozen diagnostic scenarios differ")
        index = np.repeat(np.arange(len(cases)), counts)
        x = paths["x"][np.arange(len(index)) + index]
        raw, u = (paths[k][:, 0] for k in ("raw", "u"))
    y = plant.expert(x).astype(np.float32).astype(np.float64)[:, 0]
    # Absolute time within the episode, including perturbations after reset.
    time = np.arange(len(index)) - s[index] + np.asarray([c["time"] for c in cases])[index]
    episode = np.asarray([c["episode"] for c in cases])[index]
    pop = []
    for c in cases:
        role = c["role"]
        if role == "train":
            role = "train_rollout" if c["demo_id"] in ids else "unused_rollout"
        elif role == "validation":
            role = "val_rollout"
        pop.append(role)
    pop = np.asarray(pop)[index]
    for label in sorted(set(pop.tolist())):
        mask = pop == label
        observe(label, x[mask], y[mask], raw[mask], u[mask], episode[mask], index[mask], time[mask])
    with atomic(out / "error-rows.npz") as tmp:
        np.savez_compressed(
            tmp,
            populations=np.array(groups),
            **{k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]},
        )
    write_csv(out / "errors.csv", rows)
    write_csv(out / "linearization.csv", derivatives)
    write_json(out / "diagnostics.json", summary)
    return summary
