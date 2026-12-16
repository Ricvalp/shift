"""Fixed training budgets, paired minibatch streams and recoverable checkpoints."""

import copy
import random
import numpy as np
import torch
from ..io import atomic, seed, write_json, sha256
from .coordinates import Scale, transitions
from .models import build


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
    # WM always uses a real previous action. Policy includes the reset convention at t=0.
    valid = [
        item for ep in eps if (item := transitions(ep, 1 if wm else H, reset=not wm)) is not None
    ]
    if wm and len(valid) != len(eps):
        raise ValueError("A designated dynamics episode lacks a real-history transition")
    if not valid:
        raise ValueError("No complete windows")
    h, u, o, _ = (np.concatenate(x) for x in zip(*valid, strict=True))
    if wm:
        return scale.h(h), scale.a(u[:, 0]), scale.o(o)
    return scale.h(h), scale.a(u)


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


def train(cfg, out, key, device, eps, *, validation=None, parent=None, extra=None):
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
        if wm:
            best_weights = checkpoint["best_weights"]
    for i in range(start + 1, steps + 1):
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
            loss = (net((1 - tau) * z + tau * c, tau, h) - (c - z)).square().sum((1, 2)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {i}")
        loss.backward()
        optimizer.step()
        if ema is not None:
            with torch.no_grad():
                for a, b in zip(ema.parameters(), net.parameters(), strict=True):
                    a.lerp_(b, 1 - cfg["ema"])
        if i % cfg["checkpoint"] == 0 or i == steps:
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise FloatingPointError("Nonfinite parameters")
            row = dict(step=i, lr=lr, loss=loss.item())
            if wm:
                row["validation"] = val_loss(net, val)
                if row["validation"] < best:
                    best, best_at = row["validation"], i
                    best_weights = copy.deepcopy(net.state_dict())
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
                    counts=counts,
                    original_counts=original_counts,
                    rng=state(sampler, noise, device),
                ),
            )
            write_json(out / "progress.json", row)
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
        original_counts=original_counts,
        added_counts=counts,
        added_seen=int((counts > 0).sum()),
        added_total=int(counts.sum()),
        scale=scale.json(),
        log=log,
        parent=sha256(parent) if parent else None,
        model=sha256(out / "model.pt"),
    )
    write_json(out / "training.json", report)
    return report
