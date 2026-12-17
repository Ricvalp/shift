"""Fixed training budgets, paired minibatch streams and recoverable checkpoints."""

import copy
import math
import random
import time

import numpy as np
import torch

from ..io import atomic, seed, sha256, write_json
from .coordinates import Scale, policy_windows, transitions
from .models import build
from .training_tracking import log_curve, log_model, log_start, series


def setup(device, key):
    random.seed(key)
    np.random.seed(key)
    torch.manual_seed(key)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.startswith("cuda"):
        torch.cuda.set_device(device)


def state(sampler, noise, device):
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        sampler=sampler.bit_generator.state,
        noise=noise.get_state(),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
    )


def restore(s, sampler, noise, device):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    sampler.bit_generator.state = s["sampler"]
    noise.set_state(s["noise"])
    torch.set_rng_state(s["cpu"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state(s["cuda"], device)


def save(path, data):
    # A path-based torch archive embeds its basename. Use a stream to keep
    # temporary filenames out of checkpoint fingerprints.
    with atomic(path) as tmp, tmp.open("wb") as stream:
        torch.save(data, stream)


def dataset(eps, scale, wm, H):
    if not wm:
        (demo,) = eps
        h, u = policy_windows(demo, H)
        return scale.h(h), scale.a(u)
    valid = [item for ep in eps if (item := transitions(ep, 1)) is not None]
    if len(valid) != len(eps):
        raise ValueError("A designated dynamics episode lacks a real-history transition")
    if not valid:
        raise ValueError("No complete windows")
    h, u, o, _ = (np.concatenate(x) for x in zip(*valid, strict=True))
    return scale.h(h), scale.a(u[:, 0]), scale.o(o)


def init(cfg, wm, parent):
    net = build(cfg, wm)
    ema = None if wm else copy.deepcopy(net).eval().requires_grad_(False)
    if parent is not None:
        parent_ck = torch.load(parent, map_location="cpu", weights_only=True)
        net.load_state_dict(parent_ck["weights"])
        ema.load_state_dict(parent_ck["ema"])
    return net, ema


@torch.no_grad()
def val_loss(net, val):
    h, u, y = val
    err = []
    for start in range(0, len(h), 2048):
        r = slice(start, start + 2048)
        err.append((net(h[r], u[r])[:, 5:10] - y[r]).square().mean(-1))
    value = torch.cat(err).double().mean().item()
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite validation loss")
    return value


def _grad_l2(net):
    # Accumulate in double precision without modifying gradients or clipping.
    norms = [
        torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float64)
        for p in net.parameters()
        if p.grad is not None
    ]
    return torch.linalg.vector_norm(torch.stack(norms)).item()


def train(
    cfg,
    out,
    key,
    device,
    eps,
    *,
    validation=None,
    parent=None,
    extra=None,
    tracker=None,
    arm="bc",
):
    """All post arms share key, ordering within cohorts and base optimizer reset."""
    wm = validation is not None
    role = "wm" if wm else "base" if parent is None else "post"
    steps, batch = cfg[role + "_steps"], cfg["batch"]
    setup(device, key)
    out.mkdir(exist_ok=True, parents=True)
    net, ema = init(cfg, wm, parent)
    net.to(device)
    if ema is not None:
        ema.to(device)
    scale = (
        Scale.fit(eps)
        if parent is None
        else Scale.load(torch.load(parent, map_location="cpu", weights_only=True)["scale"])
    )

    def tensors(xs):
        return tuple(torch.as_tensor(x, device=device, dtype=torch.float32) for x in xs)

    data = tensors(dataset(eps, scale, wm, cfg["H"]))
    if wm:
        val = tensors(dataset(validation, scale, True, 1))
    n = len(data[0])
    nadded = int(cfg["added_fraction"] * batch) if extra is not None else 0
    if nadded:
        added = tensors((scale.h(extra[0]), scale.a(extra[1])))
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sampler = np.random.default_rng(seed(key, "indices"))
    noise = torch.Generator(device=device).manual_seed(seed(key, "noise"))
    start, best, best_at, log = 0, float("inf"), None, []
    curve = []
    prefix = series(role, arm)
    interval = max(1, cfg["checkpoint"] // 5)
    losses = []

    def emit(callback, *args):
        if tracker is not None:
            # Even callbacks that use global RNGs cannot advance the learner's streams.
            rng = state(sampler, noise, device)
            try:
                tracker.send(callback, prefix, *args)
            finally:
                restore(rng, sampler, noise, device)

    resume = out / "resume.pt"
    counts = np.zeros(len(extra[0]) if nadded else 0, dtype=np.int64)
    original_counts = np.zeros(n, dtype=np.int64)
    if resume.exists():
        # This is our private, locally written restart file. Never load external pickle files.
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        net.load_state_dict(checkpoint["weights"])
        if ema is not None:
            ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start, best, best_at, log, counts, original_counts = (
            checkpoint[k] for k in ("step", "best", "best_at", "log", "counts", "original_counts")
        )
        restore(checkpoint["rng"], sampler, noise, device)
        curve = checkpoint["curve"]
        if wm:
            best_weights = checkpoint["best_weights"]
    emit(log_start, start, False)
    if curve:
        emit(log_curve, curve)
    tick = time.monotonic()
    for i in range(start + 1, steps + 1):
        checkpoint_due = i % cfg["checkpoint"] == 0 or i == steps
        log_due = i == 1 or i % interval == 0 or checkpoint_due
        lr = cfg["lr"] * min(1.0, i / max(1, cfg["warmup"]))
        for group in optimizer.param_groups:
            group["lr"] = lr
        # Always draw a full original batch first. The same first slots are retained in every arm.
        idx = sampler.integers(n, size=batch)[: batch - nadded]
        np.add.at(original_counts, idx, 1)
        batch_data = [x[idx] for x in data]
        coin = sampler.random(batch)
        if nadded:
            j = (coin[:nadded] * len(added[0])).astype(int)
            np.add.at(counts, j, 1)
            batch_data = [torch.cat([x, y[j]]) for x, y in zip(batch_data, added)]
        optimizer.zero_grad(set_to_none=True)
        if wm:
            h, u, y = batch_data
            loss = (net(h, u)[:, 5:10] - y).square().mean()
        else:
            h, c = batch_data
            z = torch.randn(c.shape, device=device, generator=noise)
            tau = torch.rand(batch, 1, 1, device=device, generator=noise)
            per_example = (net((1 - tau) * z + tau * c, tau, h) - (c - z)).square().sum((1, 2))
            loss = per_example.mean()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at update {i}")
        losses.append(value)
        loss.backward()
        if log_due:
            grad = _grad_l2(net)
            if not math.isfinite(grad):
                raise FloatingPointError(f"Nonfinite gradient norm at update {i}")
        optimizer.step()
        if ema is not None:
            with torch.no_grad():
                for a, b in zip(ema.parameters(), net.parameters(), strict=True):
                    a.lerp_(b, 1 - cfg["ema"])
        if not log_due:
            continue
        row = dict(
            step=i,
            lr=lr,
            loss=value,
            interval_loss=math.fsum(losses) / len(losses),
            interval_updates=len(losses),
            grad_l2=grad,
            examples=i * batch,
            original_total=int(original_counts.sum()),
            original_seen=int(np.count_nonzero(original_counts)),
            added_total=int(counts.sum()),
            added_seen=int(np.count_nonzero(counts)),
        )
        losses.clear()
        if nadded:
            row["original_batch_loss"] = per_example[:-nadded].detach().double().mean().item()
            row["added_batch_loss"] = per_example[-nadded:].detach().double().mean().item()
        curve.append(row)
        if checkpoint_due:
            if row["original_total"] != i * (batch - nadded) or row["added_total"] != i * nadded:
                raise ArithmeticError("Sample counts do not match the fixed batch allocation")
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise FloatingPointError("Nonfinite parameters")
            if wm:
                row["validation"] = val_loss(net, val)
                if row["validation"] < best:
                    best, best_at = row["validation"], i
                    best_weights = copy.deepcopy(net.state_dict())
                row.update(best_validation=best, best_update=best_at)
            log.append(row)
            save(
                resume,
                dict(
                    weights=net.state_dict(),
                    ema=ema.state_dict() if ema else None,
                    optimizer=optimizer.state_dict(),
                    step=i,
                    best=best,
                    best_at=best_at,
                    best_weights=best_weights if wm else None,
                    log=log,
                    curve=curve,
                    counts=counts,
                    original_counts=original_counts,
                    rng=state(sampler, noise, device),
                ),
            )
            write_json(out / "progress.json", row)
        if tracker is not None:
            # Timing belongs only to live events. Never replay a historical rate
            # as a new measurement or persist it in deterministic training logs.
            elapsed = time.monotonic() - tick
            live = row.copy()
            if elapsed > 0:
                live["updates_per_second"] = row["interval_updates"] / elapsed
            emit(log_curve, [live])
            tick = time.monotonic()
    save(
        out / "model.pt",
        dict(
            weights=best_weights if wm else net.state_dict(),
            ema=ema.state_dict() if ema else None,
            scale=scale.json(),
        ),
    )
    report = dict(
        role=role,
        key=key,
        updates=steps,
        choice=best_at if wm else steps,
        total=steps * batch,
        original_windows=n,
        demonstration_actions=None if wm else len(eps[0].actions),
        demonstration_observations=None if wm else len(eps[0].obs),
        original_counts=original_counts,
        added_counts=counts,
        added_seen=int((counts > 0).sum()),
        added_total=int(counts.sum()),
        scale=scale.json(),
        log=log,
        curve=curve,
        parent=sha256(parent) if parent else None,
        model=sha256(out / "model.pt"),
    )
    write_json(out / "training.json", report)
    emit(log_model, report)
    return report
