"""Offline pendulum students. All fit and evaluation entry points are opt-in.

Both architectures predict physical torque from the current state alone.
The H=1 base uses the exact initialization, embedding, mini-batch ordering
and optimizer of the historical BC. A chunk uses the same trunk with H
outputs and a single train-only torque scale for all positions.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from rechunk.io import digest, sha256, write_csv, write_json
from rechunk.io import seed as derive_seed
from rechunk.recovery.pendulum import ACTION_LIMIT


def _pairs(x, y, H):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or x.shape[1] != 2 or y.shape != (len(x), H):
        raise ValueError(f"Expected (N,2) states and (N,{H}) targets")
    if any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (x, y)):
        raise ValueError("Nonfinite or non-real supervision")
    if np.any((y < -ACTION_LIMIT) | (y > ACTION_LIMIT)):
        raise ValueError("Supervision exceeds the physical torque bound")
    return tuple(np.array(a, dtype=np.float64, order="C", copy=True) for a in (x, y))


def windows(states, commands, H):
    """Enumerate (episode, start) in order, never crossing a terminal state."""
    x, u = np.asarray(states), np.asarray(commands)
    if u.ndim != 3 or u.shape[2] != 1 or x.shape != (len(u), u.shape[1] + 1, 2):
        raise ValueError("Expected one successor per command within each episode")
    if type(H) is not int or not 1 <= H <= u.shape[1] or not len(x):
        raise ValueError("Cannot form a complete demonstration window")
    chunks = np.lib.stride_tricks.sliding_window_view(u[..., 0], H, axis=1)
    starts = x[:, : chunks.shape[1]]
    return _pairs(starts.reshape(-1, 2), chunks.reshape(-1, H), H)


def _data(path, H, count):
    with np.load(path, allow_pickle=False) as data:
        if not 1 <= count <= len(data["x"]):
            raise ValueError("Unavailable training episode count")
        train_ids = data["train_ids"].tolist()
        val_ids = data["val_ids"].tolist()
        if (
            len(train_ids) != len(data["x"])
            or len(val_ids) != len(data["val_x"])
            or len(set(train_ids + val_ids)) != len(train_ids) + len(val_ids)
        ):
            raise ValueError("Repeated or overlapping training and validation episodes")
        ids = train_ids[:count]
        contiguous = data["valid_continuation"]
        if contiguous.shape != data["u"].shape[:2] or not contiguous[:count, :-1].all():
            raise ValueError("Training trajectories must be continuous")
        train = windows(data["x"][:count], data["u"][:count], H)
        val = windows(data["val_x"], data["val_u"], H)
    return train, val, ids, val_ids


def _hash_pairs(pairs):
    return digest([(v.shape, v.dtype.str, hashlib.sha256(v).hexdigest()) for v in pairs])


def _schedule(updates, batch, seed, width, count, H, lr, post, snapshots):
    if any(type(n) is not int or n < 1 for n in (updates, batch, width, count, H)):
        raise ValueError("Positive integer budget, width, count, batch and horizon required")
    if type(seed) is not int or not 0 <= seed < 2**63 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid training seed or learning rate")
    if post and batch % 2:
        raise ValueError("Post-training requires an even batch for the 50/50 split")
    if len(set(snapshots)) != len(snapshots) or any(
        type(n) is not int or not 1 <= n <= updates for n in snapshots
    ):
        raise ValueError("Expected distinct checkpoint updates in the training budget")
    return {
        "updates": updates,
        "batch": batch,
        "seed": seed,
        "width": width,
        "count": count,
        "H": H,
        "lr": float(lr),
        "snapshots": sorted(snapshots),
        "post": post,
        "weight_decay": 1e-5,
        "sampling": "paired_replacement" if post else "shuffled_epochs_with_tail",
    }


def _build(H, width, seed):
    import torch

    from rechunk.recovery.pendulum_learning import _MLP

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = _MLP("bc", width)
        if H > 1:
            net.layers[-1] = torch.nn.Linear(width, H)
    return net.float()


def _check_state(net, optim=None):
    import torch

    if not all(torch.isfinite(v).all() for v in net.state_dict().values()) or not (
        (net.x_scale > 0).all() and (net.y_scale > 0).all()
    ):
        raise FloatingPointError("Invalid policy weights or normalizer")
    if optim is not None:
        for state in optim.state.values():
            if not all(torch.isfinite(v).all() for v in state.values()):
                raise FloatingPointError("Nonfinite optimizer state")
            if (state["exp_avg_sq"] < 0).any():
                raise FloatingPointError("Invalid Adam second moment")


def _restore(net, path, H):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["kind"] != ("bc" if H == 1 else "chunk_bc") or saved.get("H", 1) != H:
        raise ValueError("Wrong pendulum policy kind or horizon")
    net.load_state_dict(saved["weights"], strict=True)
    _check_state(net)
    return saved


def load(path: Path, H: int, width: int = 128) -> Callable[[np.ndarray], np.ndarray]:
    """Frozen CPU predictor returning raw (N,H) torques. Evaluation applies the box."""
    import torch

    from rechunk.recovery.pendulum_learning import _embed

    torch.set_num_threads(1)
    net = _build(H, width, 0)
    _restore(net, Path(path) / "model.pt", H)
    net.double().eval().requires_grad_(False)

    @torch.no_grad()
    def policy(states):
        x = np.array(states, dtype=np.float64, copy=True)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("Expected finite states with shape (N,2)")
        y = net.predict(_embed(torch.from_numpy(x)))
        if y.shape != (len(x), H) or not torch.isfinite(y).all():
            raise FloatingPointError("Invalid pendulum student prediction")
        return y.numpy()

    return policy


def _tensors(pairs):
    import torch

    from rechunk.recovery.pendulum_learning import _embed

    x, u = pairs
    return _embed(torch.from_numpy(x)).float(), torch.from_numpy(u).float()


def _metrics(net, data, prefix):
    """Whole-split errors at this checkpoint, distinct from the online fit loss."""
    import torch

    with torch.no_grad():
        x, y = data
        raw = net.predict(x).double()
        err = raw.clamp(-ACTION_LIMIT, ACTION_LIMIT) - y.double()
        values = {
            "action_rmse": err.square().mean().sqrt(),
            "first_rmse": err[:, 0].square().mean().sqrt(),
            "raw_rmse": (raw - y).square().mean().sqrt(),
            "saturation": (raw.abs() >= ACTION_LIMIT).double().mean(),
            "target_saturation": (y.abs() >= ACTION_LIMIT).double().mean(),
            "raw_peak": raw.abs().max(),
        }
        return {f"{prefix}_{name}": float(v) for name, v in values.items()}


def _record_draw(seen, chain, ids):
    """Track unique rows and the exact ordered stream, including repeated examples."""
    seen[ids] = True
    return digest([chain, len(ids), hashlib.sha256(ids).hexdigest()])


def _exposure(n, batch, step, post):
    """Account for the short last batch of each epoch during pretraining."""
    if post:
        return step * batch
    epochs, within = divmod(step, math.ceil(n / batch))
    return epochs * n + within * batch


def train(
    data_path: Path,
    out: Path,
    *,
    H: int,
    count: int,
    seed: int,
    updates: int,
    batch: int,
    width: int,
    lr: float,
    parent: Path | None,
    added: tuple | None,
    log: Callable | None,
    replay_log: bool = False,
    snapshots: tuple[int, ...] = (),
) -> None:
    """Pretrain or fork from a shared checkpoint, resuming only an identical task."""
    import torch

    from rechunk.recovery.pendulum_learning import _save

    post = parent is not None
    schedule = _schedule(updates, batch, seed, width, count, H, lr, post, snapshots)
    if added is not None and not post:
        raise ValueError("Added supervision requires a pretrained parent")
    torch.set_num_threads(1)
    data_path, out = Path(data_path), Path(out)
    archive = data_path / "d3.npz"
    parent_file = Path(parent) / "model.pt" if post else None
    if out.resolve() == data_path.resolve() or (
        post and out.resolve() == parent_file.parent.resolve()
    ):
        raise ValueError("Never overwrite the training archive or parent")
    out.mkdir(parents=True, exist_ok=True)
    restart = out / "resume.pt"
    if (out / "model.pt").exists() and not restart.exists():
        raise FileExistsError("Output already contains an unrelated policy")

    base, validation, ids, val_ids = _data(archive, H, count)
    extra = _pairs(*added, H) if added is not None else None
    n, n_added = len(base[0]), 0 if extra is None else len(extra[0])
    meta = dict(
        **schedule,
        kind="bc" if H == 1 else "chunk_bc",
        n_rows=n,
        n_added=n_added,
        train_ids=ids,
        val_ids=val_ids,
        data_sha256=sha256(archive),
        parent_sha256=sha256(parent_file) if post else None,
        added_sha256=_hash_pairs(extra) if extra is not None else None,
        fallback=extra is not None and n_added == 0,
        selection="last",
        device="cpu",
        dtype="float32",
    )
    identity = digest(meta)
    expert, val = _tensors(base), _tensors(validation)
    second = _tensors(extra) if n_added else expert
    net = _build(H, width, seed)
    if post:
        saved = _restore(net, parent_file, H)
        if saved.get("data_sha256") != meta["data_sha256"] or saved.get("count") != count:
            raise ValueError("Parent trained on a different archive or episode count")
        if saved.get("post") is not False or saved["updates"] != saved["budget_updates"]:
            raise ValueError("Post-training requires a final demonstration-only checkpoint")
    else:
        # Pool all torque positions to avoid weighting low-variance offsets more heavily.
        net.normalize_from(expert[0], expert[1].reshape(-1, 1))

    optim = torch.optim.Adam(
        net.parameters(), lr=schedule["lr"], weight_decay=schedule["weight_decay"]
    )
    keys = [derive_seed("pendulum-post", seed, i) for i in range(2)] if post else [seed]
    streams = [torch.Generator().manual_seed(k) for k in keys]
    pending = torch.empty(0, dtype=torch.long)
    seen = [np.zeros(n, bool), np.zeros(len(second[0]), bool)]
    chains, curve, snapshot_ids = [None, None], [], {}
    start = examples = 0

    if restart.is_file():
        last = torch.load(restart, map_location="cpu", weights_only=True)
        if last["identity"] != identity:
            raise ValueError("Supervision, parent or training schedule changed on resume")
        net.load_state_dict(last["weights"])
        optim.load_state_dict(last["optimizer"])
        _check_state(net, optim)
        for stream, state in zip(streams, last["streams"], strict=True):
            stream.set_state(state)
        start, examples = last["updates"], last["examples"]
        pending, chains, curve = last["pending"], last["chains"], last["curve"]
        seen = [x.numpy() for x in last["seen"]]
        snapshot_ids = last["snapshot_ids"]
        if (
            not 1 <= start <= updates
            or curve[-1]["updates"] != start
            or examples != _exposure(n, batch, start, post)
            or len(pending) != (0 if post else (-examples) % n)
        ):
            raise ValueError("Corrupt checkpoint history")
        for step in snapshots:
            if step <= start and snapshot_ids[str(step)] != sha256(out / f"step-{step}/model.pt"):
                raise ValueError(f"Missing or changed diagnostic checkpoint at {step}")
        if replay_log and log is not None:
            for record in curve:
                log(record["updates"], record.copy())

    def model(step):
        return dict(
            meta,
            identity=identity,
            updates=step,
            budget_updates=updates,
            epoch=curve[-1]["epoch"],
            weights=net.state_dict(),
        )

    totals = torch.zeros(2, dtype=torch.float64)
    interval_n = 0
    for step in range(start + 1, updates + 1):
        if post:
            # Separate streams keep the clean half unchanged across pool sizes.
            i, j = [
                torch.randint(length, (batch // 2,), generator=g)
                for length, g in zip((n, len(second[0])), streams, strict=True)
            ]
            x, y = [torch.cat((a[i], b[j])) for a, b in zip(expert, second, strict=True)]
            chains[1] = _record_draw(seen[1], chains[1], j.numpy())
        else:
            if not len(pending):
                pending = torch.randperm(n, generator=streams[0])
            i, pending = pending[:batch], pending[batch:]
            x, y = (v[i] for v in expert)
        chains[0] = _record_draw(seen[0], chains[0], i.numpy())
        pred = net(net.inputs(x))
        loss = (pred - (y - net.y_shift) / net.y_scale).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {step}")
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in net.parameters()]))
        if not torch.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient at update {step}")
        optim.step()
        interval_n += len(y)
        examples += len(y)
        totals += len(y) * torch.stack((loss, grad)).detach().double()
        if step not in snapshots and step != updates and step % max(8, math.ceil(n / batch)):
            continue

        _check_state(net, optim)
        loss_avg, norm_avg = (totals / interval_n).tolist()
        expert_examples = examples // 2 if n_added else examples
        row = dict(
            updates=step,
            examples=examples,
            expert_examples=expert_examples,
            added_examples=examples - expert_examples,
            epoch=expert_examples / n,
            lr=schedule["lr"],
            loss=loss_avg,
            grad_l2=norm_avg,
            **_metrics(net, expert, "train"),
            **_metrics(net, val, "val"),
        )
        if n_added:
            row.update(_metrics(net, second, "added"))
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(f"Nonfinite metrics at update {step}")
        curve.append(row)
        totals.zero_()
        interval_n = 0
        if step in snapshots:
            dst = out / f"step-{step}/model.pt"
            _save(dst, model(step))
            snapshot_ids[str(step)] = sha256(dst)
        _save(
            restart,
            {
                "identity": identity,
                "updates": step,
                "examples": examples,
                "weights": net.state_dict(),
                "optimizer": optim.state_dict(),
                "streams": [g.get_state() for g in streams],
                "pending": pending.clone(),
                "seen": [torch.from_numpy(a) for a in seen],
                "chains": chains,
                "curve": curve,
                "snapshot_ids": snapshot_ids,
            },
        )
        write_csv(out / "learning.csv", curve)
        if log is not None:
            log(step, row.copy())

    if examples != _exposure(n, batch, updates, post):
        raise ArithmeticError("Incorrect supervision exposure")
    unique_clean = (seen[0] | seen[1]).sum() if post and not n_added else seen[0].sum()
    write_csv(out / "learning.csv", curve)
    _save(out / "model.pt", model(updates))
    write_json(
        out / "fit.json",
        dict(
            **meta,
            identity=identity,
            final=curve[-1],
            snapshot_ids=snapshot_ids,
            unique_expert_rows=int(unique_clean),
            unique_added_rows=int(seen[1].sum()) if n_added else 0,
            draw_seeds=keys,
            draw_hashes=chains,
        ),
    )
