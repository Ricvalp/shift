"""One fixed seed and deployment interval. The K=4 baseline comes from saved trials."""

import csv
import shutil
import time
from pathlib import Path

import numpy as np

from rechunk.artifacts import Journal, receipt, transaction
from rechunk.io import atomic, read_json, seed, sha256, write_csv, write_json
from rechunk.recovery import pushing
from rechunk.recovery.gallery import write_gallery
from rechunk.recovery.telemetry import session

from . import design
from .metrics import METRICS, paired, score


def check_trace(x, u, goal, initial, target, steps, k, original):
    """The first shared prefix must be identical before the two schedules diverge."""
    n = len(initial)
    if (
        x.shape != (n, steps + 1, 8)
        or u.shape != (n, steps, 2)
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
        or np.abs(u).max() > pushing.ACTION_LIMIT
        or not np.array_equal(goal, target)
        or not np.array_equal(x[:, 0], initial)
    ):
        raise ValueError("Invalid rollout, goal or handoff")
    stop = min(k, 4) if k != 4 else steps
    if not np.array_equal(u[:, :stop], original["u"][:, :stop]) or not np.array_equal(
        x[:, : stop + 1], original["x"][:, : stop + 1]
    ):
        raise ValueError("Frozen K=4 prefix differs. Check EMA weights, handoff order and RNG.")


def trial_index(groups):
    return [
        dict(
            group=j,
            row=i,
            handoff_step=q,
            **{a: r[a] for a in ("phase", "type", "draw", "dx", "dy") if a in r},
        )
        for j, (_, q, rows) in enumerate(groups)
        for i, r in enumerate(rows)
    ]


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("x", "u", "goal")}


def _evaluate(folder, out, cfg, fit, k, groups, reference, goal, journal):
    """Cache only byte-identical checkpoints within a seed, with the same handoffs and RNG."""
    checkpoint = folder / "policy.pt"
    fingerprint = sha256(checkpoint)
    scores, examples = [], {}
    network = None
    for j, (phase, q, rows) in enumerate(groups):
        initial = np.stack([r["state"] for r in rows])
        steps = pushing.STEPS - q
        filename = f"eval-{j}.npz"
        source = folder / filename
        dest = out / "rollouts" / fingerprint / filename
        key = str(dest.relative_to(out))

        def compute(dest=dest, source=source, initial=initial, steps=steps, phase=phase):
            nonlocal network
            with atomic(dest) as tmp:
                if k == 4:
                    shutil.copyfile(source, tmp)
                else:
                    from rechunk.recovery.students import deploy, load

                    if network is None:
                        ck, network = load(cfg, checkpoint, "cpu")
                        if ck["step"] != cfg["post_steps"]:
                            raise ValueError(f"Incomplete post-training checkpoint {checkpoint}")
                    # Keep the original batch order, even when reporting only a single split.
                    _, x, u = deploy(
                        network, dict(cfg, K=k), initial, steps, seed(fit, "deploy", phase)
                    )
                    np.savez_compressed(tmp, x=x, u=u, goal=goal)
                current = _read(tmp)
                check_trace(
                    **current,
                    initial=initial,
                    target=goal,
                    steps=steps,
                    k=k,
                    original=_read(source),
                )
            return sha256(dest)

        expected = journal.get(key, compute)
        if sha256(dest) != expected:
            raise ValueError(f"Corrupt saved rollout {dest}")
        current = _read(dest)
        check_trace(
            **current, initial=initial, target=goal, steps=steps, k=k, original=_read(source)
        )
        scores.append(score(current["x"], reference[q:], goal))
        if phase == "contact":
            # The same controlled draw is shown irrespective of method or outcome.
            i = next(
                i
                for i, r in enumerate(rows)
                if r["type"] == "controlled"
                and r["draw"] == 0
                and r["dx"] == 0
                and r["dy"] == max(cfg["offsets"])
            )
            examples = {
                "expert": reference[q:],
                "current": current["x"][i],
                "original": _read(source)["x"][i],
            }
    return fingerprint, {m: np.concatenate([s[m] for s in scores]) for m in scores[0]}, examples


def _select(scores, mask):
    return {name: v[mask] for name, v in scores.items()}


def _verify_original(values, rows, index):
    if len(rows) != len(index):
        raise ValueError("Missing or repeated reference trials")
    for i, (trial, r) in enumerate(zip(index, rows, strict=True)):
        if (
            any(str(v) != r[field] for field, v in trial.items())
            or str(values["success"][i]) != r["success"]
            or str(values["final_success"][i]) != r["final_success"]
            or int(r["first_success"] or -1) != values["first_success"][i]
            or abs(float(r["min_goal_error"]) - values["min_goal_error"][i]) > 1e-12
        ):
            raise ValueError(f"Original trial disagrees with saved trace at row {i}")


def summaries(fit, cell, k, index, scores, baseline):
    policies, comparisons = [], []
    for split in design.SPLITS:
        mask = np.array([t["type"] == split for t in index])
        shared = {"seed": fit, "cell": cell, "k": k, "type": split, "trials": int(mask.sum())}
        data = {n: _select(v, mask) for n, v in scores.items()}
        for name, values in data.items():
            means = {m: float(values[m].mean()) for m in METRICS}
            policies.append(dict(shared, policy=name, **means))
            if k != 4:
                delta = paired(values, _select(baseline[name], mask))
                comparisons.append(dict(shared, left=name, right=name, right_k=4, **delta))
        for left, right in design.PAIRS:
            comparisons.append(
                dict(shared, left=left, right=right, right_k=k, **paired(data[left], data[right]))
            )
    return policies, comparisons


def _baseline(path, cell):
    table = read_json(path / "trace-map.json")
    with np.load(path / "scores.npz", allow_pickle=False) as stored:
        return {p: {m: stored[f"{table[cell][p]}/{m}"] for m in METRICS} for p in design.POLICIES}


def _movies(logger, cell, examples, k, goal):
    def movie(name, tracks):
        logger.movie(f"{cell}-{name}", tracks, goal=goal, dt=pushing.DT)

    ref = examples["ReCHUNK"]["expert"]
    movie(
        "all",
        {
            "Expert": ref,
            "Continued BC": examples["Continued BC"]["current"],
            "PATCH": examples["ReCHUNK"]["current"],
            "Shooting": examples["Shooting"]["current"],
        },
    )
    movie(
        "matched",
        {
            "Expert": ref,
            "PATCH": examples["Matched PATCH"]["current"],
            "Shooting": examples["Matched shooting"]["current"],
        },
    )
    if k != 4:
        movie(
            "interval",
            {
                "Expert": ref,
                "PATCH K=4": examples["ReCHUNK"]["original"],
                f"PATCH K={k}": examples["ReCHUNK"]["current"],
            },
        )


def _run(src, out, cfg, fit, k, logger):
    groups = read_json(src / "base/handoffs.json")
    index = trial_index(groups)
    write_json(out / "handoffs.json", groups)
    with np.load(src / "base/data.npz", allow_pickle=False) as data:
        ref, goal = data["x"][0], data["goal"]
    journal = Journal(out / "rollouts.jsonl")
    mapping, arrays, trials, policies, comparisons = {}, {}, [], [], []
    for cell in design.CELLS:
        scores, examples, mapping[cell] = {}, {}, {}
        if k == 4:
            with (src / cell / "evaluation.csv").open(newline="") as stream:
                original = list(csv.DictReader(stream))
        for policy in design.POLICIES:
            start = time.monotonic()
            folder = src / cell / "students" / design.slug(policy)
            fingerprint, values, example = _evaluate(
                folder, out, cfg, fit, k, groups, ref, goal, journal
            )
            if k == 4:
                _verify_original(values, [r for r in original if r["policy"] == policy], index)
            scores[policy], examples[policy], mapping[cell][policy] = values, example, fingerprint
            for m, v in values.items():
                arrays[f"{fingerprint}/{m}"] = v
            trials.extend(
                dict(
                    seed=fit,
                    cell=cell,
                    k=k,
                    policy=policy,
                    **t,
                    **{m: v[i].item() for m, v in values.items()},
                )
                for i, t in enumerate(index)
            )
            print(f"K={k} seed {fit} {cell} {policy} · {time.monotonic() - start:.1f}s", flush=True)
        baseline = {} if k == 4 else _baseline(out.parents[1] / "k4" / out.name, cell)
        rows, pairs = summaries(fit, cell, k, index, scores, baseline)
        for r in rows:
            logger.metrics(f"{cell}/{r['type']}/{design.slug(r['policy'])}", r)
        for r in pairs:
            names = f"{design.slug(r['left'])}-vs-{design.slug(r['right'])}-k{r['right_k']}"
            logger.metrics(f"paired/{cell}/{r['type']}/{names}", r)
        policies.extend(rows)
        comparisons.extend(pairs)
        _movies(logger, cell, examples, k, goal)
    write_json(out / "trace-map.json", mapping)
    with atomic(out / "scores.npz") as tmp:
        np.savez_compressed(tmp, **arrays)
    write_csv(out / "trials.csv", trials)
    write_csv(out / "policies.csv", policies)
    write_csv(out / "comparisons.csv", comparisons)
    write_gallery(out, out / "motion.html", sorted((out / "motion").glob("*.npz")))


def run(root, plan, fit, k, mode, resume):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    src = design.original(Path(plan["source"]), fit)
    source = design.source_info(src, fit, plan["source_cfg"], plan["code"], plan["dependencies"])
    if source != plan["sources"][str(fit)]:
        raise ValueError("Archived source changed")
    path = root / f"k{k}" / f"seed-{fit}"
    ident, info, parents = design.identity(plan, fit, k)
    if k != 4:
        baseline = root / "k4" / path.name
        receipt(baseline, design.identity(plan, fit, 4)[0])
        if read_json(baseline / "handoffs.json") != read_json(src / "base/handoffs.json"):
            raise ValueError("Different evaluation starts across intervals")
    if (path / "DONE.json").exists():
        receipt(path, ident)
        return
    with transaction(path, ident, info, parents, resume):
        # The journal retains the expensive rollouts. A retry regenerates derived logs.
        (path / "metrics.jsonl").unlink(missing_ok=True)
        with session(mode, "pushing", path, info["group"], info["cell"], info) as logger:
            _run(src, path, plan["source_cfg"], fit, k, logger)
