"""Out-of-sample, autonomous pendulum evaluation for experiments 1C and 1D.

The evaluation bank contains expert rollouts and identifiers. Only the current
state is exposed to a policy. Every case is a fresh closed-loop branch, scored
on the state before each action until the original 500-step deadline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rechunk.io import atomic, digest, read_json, write_csv, write_json
from rechunk.recovery import pendulum as plant

from .eval_diagnostics import diagnostics

__all__ = ["create_bank", "diagnostics", "evaluate", "path", "paths"]

STEPS = 500
HOLD = 100
TIMES = (100, 350)
RADII = (0.5, 1.0, 2.0, 4.0)
SPLITS = {"diagnostic": 1, "pilot": 2, "test": 3}
UPRIGHT_COS = -np.cos(np.deg2rad(8.0))
LIMIT = plant.ACTION_LIMIT


def _generator(split, seed, stream):
    # Domain separate the reset and perturbation streams, independently of
    # episode count or policy seed. Varying the bank size retains its prefix.
    return np.random.default_rng([0x1C1D, SPLITS[split], stream, seed])


def _resets(split, seed, count, training, validation):
    x = _generator(split, seed, 0).uniform([-1, -0.5], [1, 0.5], size=(count, 2))
    pool = np.concatenate((training, validation, x), axis=0)
    if len(np.unique(pool, axis=0)) != len(pool):
        raise ValueError("Non-independent evaluation reset or overlapping demonstrations")
    return x


def _offsets(x, gen, tau, envelope):
    """Match directions across radii. Do not select by recovery outcome."""
    for attempt in range(101):
        phi = float(gen.uniform(-np.pi, np.pi))
        delta = tau * np.array([np.cos(phi), np.sin(phi)]) * plant.STATE_SCALE
        if abs(x[1] + max(RADII) * delta[1]) <= envelope:
            return delta, phi, attempt
    raise RuntimeError("Could not draw a feasible direction for all evaluation radii")


def _boundary_cases(starts, data):
    """Same queries and 500-step deadline as the earlier frozen-BC utility test."""
    for s in starts:
        i, t = s["episode"], s["time"]
        if STEPS - t < HOLD:
            continue
        x = data["x"][i, t]
        q = np.asarray(s["query"], dtype=np.float64)
        yield {
            "role": "boundary",
            "episode": -1 - int(s["episode_id"]),
            "x": x,
            "time": t,
            "radius": s["radius"],
            "delta": q - x,
            "phase": "boundary",
            "demo_id": int(s["episode_id"]),
            "redraws": s["redraws"],
            "source_start": s["start"],
            "query": q,
        }


def _cases(split, seed, episodes, data, tau, envelope, starts):
    initial = _resets(split, seed, episodes, data["x"][:, 0], data["val_x"][:, 0])
    # Recorded expert actions are rounded to float32 before integration.
    nominal, _ = plant._demonstrate(initial, STEPS, 0, seed)
    rng = _generator(split, seed, 1)
    cases = []

    def add(
        role,
        episode,
        x,
        time=0,
        radius=0.0,
        delta=(0.0, 0.0),
        phase="reset",
        phi=None,
        redraws=0,
        demo_id=None,
        source_start=None,
        query=None,
    ):
        # Preserve the archived query exactly, including floating-point rounding.
        q = x + np.asarray(delta) if query is None else query
        cases.append(
            {
                "case": len(cases),
                "split": split,
                "role": role,
                "episode": episode,
                "time": time,
                "steps": STEPS - time,
                "radius": radius,
                "phase": phase,
                "theta": float(q[0]),
                "omega": float(q[1]),
                "dtheta": float(delta[0]),
                "domega": float(delta[1]),
                "direction_rad": phi,
                "redraws": redraws,
                "demo_id": demo_id,
                "source_start": source_start,
            }
        )

    for i, trace in enumerate(nominal):
        add("clean", i, trace[0])
        for t in TIMES:
            x = trace[t]
            past = trace[t - 24 : t + 1]
            stable = np.all(np.cos(past[:, 0]) <= UPRIGHT_COS) and np.max(np.abs(past[:, 1])) <= 0.5
            phase = "stabilized" if stable else "swing"
            if abs(x[1]) > envelope:
                raise ValueError("Held-out expert anchor exceeds frozen angular speed envelope")
            add("anchor", i, x, t, phase=phase)
            delta, phi, redraws = _offsets(x, rng, tau, envelope)
            for radius in RADII:
                add("perturbed", i, x, t, radius, radius * delta, phase, phi, redraws)
    if split == "diagnostic":
        for case in _boundary_cases(starts, data):
            add(**case)
        # Negative IDs isolate observed source resets and grid probes from
        # independent episodes. The full eight source resets are always shown.
        for role, key, ids in [("train", "x", "train_ids"), ("validation", "val_x", "val_ids")]:
            for trace, source_id in zip(data[key], data[ids], strict=True):
                add(role, -1 - int(source_id), trace[0], demo_id=int(source_id))
        for j, angle in enumerate(np.linspace(-0.08, 0.08, 5)):
            for k, speed in enumerate(np.linspace(-0.4, 0.4, 5)):
                offset = np.array([angle, speed])
                add(
                    "probe",
                    -1001 - 5 * j - k,
                    np.array([np.pi, 0.0]),
                    radius=float(np.linalg.norm(offset / plant.STATE_SCALE) / tau),
                    delta=offset,
                    phase="balance",
                )
    return cases


def _rollout(cases, policy, H, K):
    """Batch independent cases by elapsed time, stop each at its own deadline.

    Arrays are packed in case order. With p = offsets[i], case i starts at
    u[p] and x[p+i] because each case has one more state than actions.
    """
    if type(H) is not int or type(K) is not int or not 1 <= K <= H:
        raise ValueError("Expected 1 <= K <= H")
    if not cases or any(
        c["case"] != i or type(c["steps"]) is not int or c["steps"] < 1 for i, c in enumerate(cases)
    ):
        raise ValueError("Cases must have ordered IDs and positive integer durations")
    n = len(cases)
    durations = np.array([c["steps"] for c in cases], dtype=np.int64)
    offsets = np.r_[0, durations.cumsum()]
    start = offsets[:-1]
    x = np.empty((n + offsets[-1], 2))
    u = np.empty((offsets[-1], 1))
    raw = np.empty_like(u)
    state = start + np.arange(n)
    x[state] = [[c["theta"], c["omega"]] for c in cases]
    if not np.isfinite(x[state]).all():
        raise ValueError("Nonfinite initial state")
    for t in range(0, int(durations.max()), K):
        active = np.flatnonzero(durations > t)
        # Advanced indexing isolates the state buffer from callable side effects.
        proposal = np.asarray(policy(x[state[active] + t]), dtype=np.float64)
        if proposal.shape != (len(active), H):
            raise ValueError(f"Expected policy output {(len(active), H)}, got {proposal.shape}")
        if not np.isfinite(proposal).all():
            raise FloatingPointError("Nonfinite action chunk before clipping")
        for j in range(min(K, int(durations.max()) - t)):
            valid = durations[active] > t + j
            ids = active[valid]
            ui = start[ids] + t + j
            xi = state[ids] + t + j
            raw[ui, 0] = proposal[valid, j]
            u[ui] = np.clip(raw[ui], -LIMIT, LIMIT)
            x[xi + 1] = plant.exact_step(x[xi], u[ui])
            if not np.isfinite(x[xi + 1]).all():
                raise FloatingPointError(f"Nonfinite rollout at step {t + j + 1}")
    return {"x": x, "u": u, "raw": raw, "offsets": offsets}


def _slice(arrays, case):
    offsets = arrays["offsets"]
    if not isinstance(case, (int, np.integer)) or not 0 <= case < len(offsets) - 1:
        raise IndexError("Unknown evaluation case")
    i, j = offsets[case : case + 2]
    return arrays["x"][i + case : j + case + 1], arrays["u"][i:j]


def paths(folder: Path, cases: list[int]) -> dict[int, tuple]:
    """Read physical states and applied torques without re-running a policy."""
    with np.load(Path(folder) / "paths.npz", allow_pickle=False) as d:
        arrays = {k: d[k] for k in ("x", "u", "offsets")}
    return {i: _slice(arrays, i) for i in cases}


def path(folder: Path, case: int) -> tuple:
    return paths(folder, [case])[case]


def _save(out, arrays):
    with atomic(out / "paths.npz") as tmp:
        np.savez_compressed(tmp, **arrays)


def _metrics(states, actions):
    """Score only the N pre-action states. Capture needs 100 observed upright steps."""
    n = len(actions)
    if n < HOLD or states.shape != (n + 1, 2) or actions.shape != (n, 1):
        raise ValueError("A full final hold interval and matching trajectory are required")
    up = np.cos(states[:-1, 0]) <= UPRIGHT_COS
    hits = np.flatnonzero(up)
    misses = np.flatnonzero(~up)
    hold = bool(up[-HOLD:].all())
    final_entry = int(misses[-1]) + 1 if misses.size else 0
    return {
        "upright_steps": len(hits),
        "occupancy": float(len(hits) / n),
        "hold": hold,
        "first_upright_s": float(hits[0] * plant.DT) if len(hits) else None,
        "first_censored": not len(hits),
        # Final uninterrupted upright streak, counted only if >= 2 seconds.
        "capture_s": final_entry * plant.DT if hold else None,
        "capture_censored": not hold,
        "duration_s": n * plant.DT,
        "saturation": float(np.mean(np.abs(actions) >= LIMIT)),
        "peak_speed": float(np.max(np.abs(states[:, 1]))),
    }


def create_bank(data_path: Path, out: Path, split: str, seed: int, episodes: int):
    """Freeze the scenario schedule and matched expert outcomes once."""
    if split not in SPLITS or type(seed) is not int or seed < 0:
        raise ValueError("Expected a predefined split and nonnegative bank seed")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("Expected a positive number of evaluation episodes")
    origin = read_json(data_path / "bank.json")
    tau, envelope = origin["tau"], origin["envelope"]
    if not (np.isfinite([tau, envelope]).all() and tau > 0 and envelope > 0):
        raise ValueError("Invalid reference spacing or angular speed envelope")
    with np.load(data_path / "d3.npz", allow_pickle=False) as archive:
        cases = _cases(split, seed, episodes, archive, tau, envelope, origin["starts"])
    expert = _rollout(cases, lambda x: plant.expert(x).astype(np.float32), 1, 1)
    for c in cases:
        scores = _metrics(*_slice(expert, c["case"]))
        c.update({f"expert_{k}": v for k, v in scores.items()})
    design = {
        "split": split,
        "seed": seed,
        "episodes": episodes,
        "anchors": list(TIMES),
        "radii": list(RADII),
        "tau": tau,
        "envelope": envelope,
        "source_bank": origin["bank_id"],
        "dt": plant.DT,
        "steps": STEPS,
        "hold_steps": HOLD,
        "upright_degrees": 8,
        "torque_limit": LIMIT,
        "cases": cases,
    }
    out.mkdir(parents=True, exist_ok=True)
    _save(out, expert)
    write_csv(out / "cases.csv", cases)
    write_json(out / "bank.json", dict(design, bank_id=digest(design)))


def evaluate(bank: Path, out: Path, policy, H: int, K: int) -> list[dict]:
    """Evaluate one checked model with no expert, teacher or planner at inference."""
    design = read_json(bank / "bank.json")
    identifier = design.pop("bank_id")
    if digest(design) != identifier:
        raise ValueError("Corrupt evaluation bank metadata")
    cases = design["cases"]
    arrays = _rollout(cases, policy, H, K)
    outcomes = []
    for c in cases:
        case = c["case"]
        scores = _metrics(*_slice(arrays, case))
        i, j = arrays["offsets"][case : case + 2]
        outcomes.append(
            dict(
                **c,
                **scores,
                H=H,
                K=K,
                queries=(c["steps"] + K - 1) // K,
                clipped=float(np.mean(np.abs(arrays["raw"][i:j]) > LIMIT)),
                gain_vs_expert=scores["upright_steps"] - c["expert_upright_steps"],
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    _save(out, arrays)
    write_csv(out / "outcomes.csv", outcomes)
    write_json(out / "outcomes.json", outcomes)
    write_json(out / "evaluation.json", {"H": H, "K": K, "bank_id": identifier, "n": len(outcomes)})
    return outcomes
