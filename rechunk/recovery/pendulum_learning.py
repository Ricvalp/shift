"""Offline pendulum dynamics and the demonstration-only continuation policy."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..io import atomic, digest, write_csv, write_json
from .pendulum import ACTION_LIMIT, DEFAULTS, G, _inputs

_KINDS = ("bc", "ccil", "standard", "multistep")


def _embed(x):
    theta, omega = x.unbind(-1)
    return torch.stack((theta.sin(), theta.cos(), omega), dim=-1)


def _project(z):
    # The normalized sine/cosine pair is the state actually fed back to the WM.
    # A degenerate prediction must fail instead of silently assigning an angle.
    v = z[..., :2]
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    safe = torch.where(torch.isfinite(norm) & (norm > 1e-8), norm, torch.nan)
    return torch.cat((v / safe, z[..., 2:]), dim=-1)


class _MLP(nn.Module):
    """Mean and mean absolute deviation of training rows, as in CCIL."""

    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        inputs, outputs = (3, 1) if kind == "bc" else (4, 3)
        self.layers = nn.ModuleList(
            [nn.Linear(inputs, width), nn.Linear(width, width), nn.Linear(width, outputs)]
        )
        self.register_buffer("x_shift", torch.zeros(inputs))
        self.register_buffer("x_scale", torch.ones(inputs))
        self.register_buffer("y_shift", torch.zeros(outputs))
        self.register_buffer("y_scale", torch.ones(outputs))

    def normalize_from(self, x, y):
        for field, a in (("x", x), ("y", y)):
            mu = a.double().mean(0)
            scale = (a.double() - mu).abs().mean(0)
            if not torch.isfinite(scale).all() or torch.any(scale < 1e-8):
                raise ValueError(
                    f"Degenerate pendulum {field} normalization. Check data and budget"
                )
            getattr(self, field + "_shift").copy_(mu)
            getattr(self, field + "_scale").copy_(scale + 1e-8)

    def inputs(self, z):
        return (z - self.x_shift) / self.x_scale

    def forward(self, normalized):
        z = self.layers[0](normalized).relu()
        return self.layers[2](self.layers[1](z).relu())

    def predict(self, features):
        return self(self.inputs(features)) * self.y_scale + self.y_shift


class World:
    """Periodic learned transition with a physical two-dimensional tangent."""

    def __init__(self, net):
        self.net = net.cpu().double().eval().requires_grad_(False)

    @torch.no_grad()
    def _eval(self, x, u, tangent):
        x, u = _inputs(x, u)
        # Broadcasted NumPy inputs can be read-only or have negative strides.
        state, action = (torch.from_numpy(a.copy()) for a in (x, u))
        z = _embed(state)
        p = self.net.inputs(torch.cat((z, action), dim=-1))
        if tangent:
            # Partial derivatives with respect to the local (q,w,u) chart.
            base = p.new_zeros((*p.shape[:-1], 4, 3))
            base[..., 0, 0] = z[..., 1]
            base[..., 1, 0] = -z[..., 0]
            base[..., 2, 1] = 1.0
            base[..., 3, 2] = 1.0
            # Keep tangent columns in the minibatch dimension. Flattening
            # allows a single dense product per layer, even for long chunks.
            jac = (base / self.net.x_scale[:, None]).transpose(-2, -1).contiguous()
        for i, layer in enumerate(self.net.layers):
            p = layer(p)
            if tangent:
                jac = nn.functional.linear(jac, layer.weight)
            if i < 2:
                p = p.relu()
                if tangent:
                    jac = jac * (p > 0).unsqueeze(-2)
        raw = z + p * self.net.y_scale + self.net.y_shift
        s, c, w = raw.unbind(-1)
        r2 = s.square() + c.square()
        cross = s * z[..., 1] - c * z[..., 0]
        dot = s * z[..., 0] + c * z[..., 1]
        if (
            not torch.isfinite(raw).all()
            or not torch.isfinite(r2).all()
            or torch.any(r2 <= 1e-16)
            or torch.any((cross.abs() < 1e-12) & (dot < 0))
        ):
            raise FloatingPointError("Invalid pendulum WM projection or ambiguous angle increment")
        if not tangent:
            theta = state[..., 0] + torch.atan2(cross, dot)
            return torch.stack((theta, w), -1).numpy()
        jac = base[..., :3, :] + jac.transpose(-2, -1) * self.net.y_scale[:, None]
        # d atan2(s,c) = (c ds - s dc)/(s² + c²). The identity in the
        # unwrapped angle cancels the rotation of the reference direction.
        dq = (c[..., None] * jac[..., 0, :] - s[..., None] * jac[..., 1, :]) / r2[..., None]
        j = torch.stack((dq, jac[..., 2, :]), dim=-2).numpy()
        if not np.isfinite(j).all():
            raise FloatingPointError("Nonfinite pendulum WM Jacobian")
        return j[..., :2], j[..., 2:3]

    def step(self, x, u):
        return self._eval(x, u, False)

    def jac(self, x, u):
        return self._eval(x, u, True)


class Policy:
    def __init__(self, net):
        self.net = net.cpu().double().eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, x):
        z = _embed(torch.from_numpy(np.array(x, dtype=np.float64, copy=True)))
        u = self.net.predict(z)
        if not torch.isfinite(u).all():
            raise FloatingPointError("Nonfinite pendulum BC action")
        return u.clamp(-ACTION_LIMIT, ACTION_LIMIT).numpy()


def _penalty(net, normalized, pred, generator):
    """CCIL soft_sampling in model-normalized input and output coordinates."""
    noise = (
        torch.randn(
            (len(normalized), 5, normalized.shape[-1]),
            dtype=normalized.dtype,
            device=normalized.device,
            generator=generator,
        )
        * 0.0003
    )
    difference = net(normalized[:, None] + noise) - pred[:, None]
    change = torch.linalg.vector_norm(difference, dim=-1)
    norm = torch.linalg.vector_norm(noise, dim=-1)
    return 0.001 * torch.relu(change / norm.clamp_min(1e-12) - 2.0).mean()


def _unrolled(net, inputs, targets, contiguous, idx, first, n):
    """Extra normalized free-rollout loss with no reset or episode crossings."""
    state = inputs[idx, :3] + first * net.y_scale + net.y_shift
    active = torch.ones_like(idx, dtype=torch.bool)
    total = state.new_zeros(())
    count = state.new_zeros(())
    for k in range(1, n):
        active = active & contiguous[idx]
        idx = torch.where(active, idx + 1, idx)
        state = torch.where(active[:, None], state, inputs[idx, :3])
        z = _project(state)
        features = torch.cat((z, inputs[idx, 3:]), dim=-1)
        state = z + net.predict(features)
        target = inputs[idx, :3] + targets[idx]
        error = (_project(state) - target) / ((k + 1) * net.y_scale)
        total = total + torch.where(active, error.square().mean(-1), 0.0).sum()
        count = count + active.sum()
    return total / count.clamp_min(1)


def _tensors(data, device, bc):
    def as_tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.float64)

    u, nxt = (as_tensor(data[key]).flatten(0, 1) for key in ("u", "x_next"))
    state = _embed(as_tensor(data["x"][:, :-1]).flatten(0, 1))
    after = _embed(nxt)
    contiguous = np.array(data["valid_continuation"], dtype=bool, copy=True)
    contiguous[:, -1] = False
    if bc:
        inputs, targets = state, u
    else:
        inputs, targets = torch.cat((state, u), dim=-1), after - state
    val = tuple(as_tensor(data[k]) for k in ("val_x", "val_u"))
    return inputs.float(), targets.float(), torch.as_tensor(contiguous.ravel(), device=device), val


@torch.no_grad()
def _validate(net, val):
    x, u = val
    state = _embed(x[:, :-1].flatten(0, 1))
    u = u.flatten(0, 1)
    if net.kind == "bc":
        out = net.predict(state.float()).clamp(-ACTION_LIMIT, ACTION_LIMIT)
        error = out.double() - u
        return {"val_action_rmse": error.square().mean().sqrt().item()}
    target = _embed(x[:, 1:].flatten(0, 1))
    pred = state + net.predict(torch.cat((state, u), dim=-1).float()).double()
    radial = torch.linalg.vector_norm(pred[:, :2], dim=-1) - 1
    s, c, w = _project(pred).unbind(-1)
    st, ct, wt = target.unbind(-1)
    dq = torch.atan2(s * ct - c * st, c * ct + s * st)
    dw = w - wt
    dist = (dq.square() + dw.square() / G).sqrt()
    return {
        "val_angle_mae_rad": dq.abs().mean().item(),
        "val_omega_mae_rad_s": dw.abs().mean().item(),
        "val_radial_mae": radial.abs().mean().item(),
        "val_one_step_mean": dist.mean().item(),
        "val_one_step_p95": torch.quantile(dist, 0.95).item(),
    }


def _build(cfg, kind, seed):
    if kind not in _KINDS:
        raise ValueError(f"Unknown pendulum model {kind!r}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return _MLP(kind, cfg["bc_width" if kind == "bc" else "wm_width"])


def load(cfg, kind, out):
    saved = torch.load(Path(out) / "model.pt", map_location="cpu", weights_only=True)
    if saved["kind"] != kind:
        raise ValueError(f"Expected {kind} checkpoint, got {saved['kind']}")
    net = _build(cfg, kind, 0)
    net.load_state_dict(saved["weights"])
    if not all(torch.isfinite(p).all() for p in net.state_dict().values()):
        raise FloatingPointError("Nonfinite pendulum model weights")
    return Policy(net) if kind == "bc" else World(net)


def _save(path, data):
    with atomic(path) as tmp, tmp.open("wb") as stream:
        torch.save(data, stream)


def _experiment_id(cfg, kind, seed, data):
    def fingerprint(a):
        return (a.shape, a.dtype.str, hashlib.sha256(np.ascontiguousarray(a)).hexdigest())

    return digest(
        [kind, seed, {k: cfg[k] for k in DEFAULTS}, {k: fingerprint(data[k]) for k in sorted(data)}]
    )


def _draw(count, n, sampler, pending):
    """Consume exactly count rows from a stream of full permutations."""
    parts = []
    while count:
        if not pending.numel():
            pending = torch.randperm(n, generator=sampler)
        used = min(count, pending.numel())
        parts.append(pending[:used])
        pending = pending[used:]
        count -= used
    return torch.cat(parts), pending


def fit(cfg, data, kind, seed, device, out, log):
    """Match either epochs or optimizer steps. Select the final checkpoint."""
    bc = kind == "bc"
    prefix = "bc" if bc else "wm"
    epochs, batch, lr = cfg[prefix + "_epochs"], cfg["batch"], cfg[prefix + "_lr"]
    if any(type(n) is not int or n < 1 for n in (epochs, batch)) or not (
        np.isfinite(lr) and lr > 0
    ):
        raise ValueError("Invalid pendulum learning rate, batch size or epochs")
    budget = None if bc else cfg["wm_updates"]
    if budget is not None and (type(budget) is not int or budget < 1):
        raise ValueError("wm_updates must be null or a positive integer")
    if kind == "multistep" and (
        type(cfg["unroll"]) is not int or not 2 <= cfg["unroll"] <= data["u"].shape[1]
    ):
        raise ValueError("The multi-step loss requires 2 <= unroll <= frames - 1")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    identity = _experiment_id(cfg, kind, seed, data)
    inputs, targets, contiguous, val = _tensors(data, device, bc)
    net = _build(cfg, kind, seed).to(device)
    net.normalize_from(inputs, targets)
    optim = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    sampler = torch.Generator().manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    restart = out / "resume.pt"
    curve, updates = [], 0
    pending = torch.empty(0, dtype=torch.long)
    if restart.is_file():
        last = torch.load(restart, map_location="cpu", weights_only=True)
        if last["identity"] != identity or last["device"] != str(device):
            raise ValueError("Pendulum resume data, settings or device changed")
        net.load_state_dict(last["weights"])
        optim.load_state_dict(last["optimizer"])
        sampler.set_state(last["sampler"])
        generator.set_state(last["noise"])
        pending = last["pending"]
        curve, updates = last["curve"], last["updates"]
    if kind == "multistep" and not contiguous.any():
        raise ValueError("No complete two-step training windows in these data")
    n = len(inputs)
    if budget is None:
        intervals = epochs
    else:
        # Report at the same update numbers across all training set sizes.
        interval = math.ceil(8 * data["u"].shape[1] / batch)
        intervals = math.ceil(budget / interval)
    for i in range(len(curve) + 1, intervals + 1):
        take = n if budget is None else min(interval, budget - updates) * batch
        perm, pending = _draw(take, n, sampler, pending)
        totals = inputs.new_zeros(4, dtype=torch.float64)
        for idx in perm.to(device).split(batch):
            features = net.inputs(inputs[idx])
            pred = net(features)
            truth = (targets[idx] - net.y_shift) / net.y_scale
            mse = (pred - truth).square().mean()
            extra = pred.new_zeros(())
            if kind == "ccil":
                extra = _penalty(net, features, pred, generator)
            elif kind == "multistep":
                extra = _unrolled(net, inputs, targets, contiguous, idx, pred, cfg["unroll"])
            loss = mse + extra
            optim.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in net.parameters()]))
            optim.step()
            updates += 1
            totals += len(idx) * torch.stack((loss, mse, extra, grad)).detach().double()
        row = dict(
            zip(("loss", "mse", "auxiliary", "grad_l2"), (totals / take).tolist(), strict=True)
        )
        row.update(_validate(net, val))
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(
                f"Pendulum {kind} fit diverged or projected to zero by update {updates}"
            )
        examples = i * n if budget is None else updates * batch
        row.update(epoch=examples / n, updates=updates, examples=examples, lr=lr)
        curve.append(row)
        if i % 5 == 0 or i == intervals:
            _save(
                restart,
                {
                    "identity": identity,
                    "device": str(device),
                    "weights": net.state_dict(),
                    "optimizer": optim.state_dict(),
                    "sampler": sampler.get_state(),
                    "pending": pending.clone(),
                    "noise": generator.get_state(),
                    "curve": curve,
                    "updates": updates,
                },
            )
            write_csv(out / "learning.csv", curve)
        if log is not None:
            log(updates, row.copy())
    expected = epochs * math.ceil(n / batch) if budget is None else budget
    if updates != expected:
        raise ArithmeticError("Incorrect number of optimizer updates")
    write_csv(out / "learning.csv", curve)
    _save(
        out / "model.pt",
        {
            "kind": kind,
            "weights": net.state_dict(),
            "identity": identity,
            "epoch": curve[-1]["epoch"],
            "updates": updates,
        },
    )
    write_json(
        out / "fit.json",
        {
            "identity": identity,
            "kind": kind,
            "seed": seed,
            "n_rows": n,
            "n_blocks": len(data["x"]),
            "validation_episodes": len(data["val_x"]),
            "budget": "epochs" if budget is None else "updates",
            "selection": "last",
            "final": curve[-1],
        },
    )
    return load(cfg, kind, out)
