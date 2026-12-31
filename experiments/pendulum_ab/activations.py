"""B2. Change only the two hidden nonlinearities of the eight-demo 1A world model.

The archived 1A trainer and its hand-coded Jacobian hardwire ReLU. Keep that
source immutable for checkpoint validation. Share the layers, normalization,
sampler, objectives and validation, and test fixed-update parity against 1A.
"""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rechunk.io import digest, read_json, sha256, write_csv, write_json
from rechunk.recovery import pendulum, pendulum_learning as original
from rechunk.recovery.transport import dynamics

ACTIVATIONS = ("relu", "silu", "softplus", "tanh")


def _activate(name, x):
    if name == "relu":
        return x.relu()
    if name == "silu":
        return F.silu(x)
    if name == "softplus":
        # beta = 1, no piecewise switch to the identity for large arguments.
        return torch.logaddexp(x, x.new_zeros(()))
    if name == "tanh":
        return x.tanh()
    raise ValueError(f"Unknown activation {name!r}")


def _derivative(name, x, y):
    if name == "relu":
        return x > 0
    if name == "silu":
        s = x.sigmoid()
        return s * (1 + x * (1 - s))
    if name == "softplus":
        return x.sigmoid()
    if name == "tanh":
        return 1 - y.square()
    raise ValueError(f"Unknown activation {name!r}")


class _Net(original._MLP):
    def __init__(self, kind, width, activation):
        super().__init__(kind, width)
        self.activation = activation

    def evaluate(self, x, dx=None):
        """Forward pass and optional tangent rows (..., directions, features)."""
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if dx is not None:
                dx = F.linear(dx, layer.weight)
            if i < len(self.layers) - 1:
                y = _activate(self.activation, x)
                if dx is not None:
                    dx = dx * _derivative(self.activation, x, y).unsqueeze(-2)
                x = y
        return x, dx

    def forward(self, normalized):
        return self.evaluate(normalized)[0]


class _World(original.World):
    @torch.no_grad()
    def _eval(self, x, u, tangent):
        state, action = (torch.from_numpy(a.copy()) for a in pendulum._inputs(x, u))
        z = original._embed(state)
        p = self.net.inputs(torch.cat((z, action), dim=-1))
        dp = None
        if tangent:
            # Jacobian of (sin q, cos q, w, u) w.r.t. the physical (q, w, u).
            base = p.new_zeros((*p.shape[:-1], 4, 3))
            base[..., 0, 0] = z[..., 1]
            base[..., 1, 0] = -z[..., 0]
            base[..., 2, 1] = base[..., 3, 2] = 1.0
            dp = (base / self.net.x_scale[:, None]).transpose(-2, -1).contiguous()
        delta, jac = self.net.evaluate(p, dp)
        raw = z + delta * self.net.y_scale + self.net.y_shift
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
        # The local derivative of the unwrapped angle is d atan2(s, c).
        jac = base[..., :3, :] + jac.transpose(-2, -1) * self.net.y_scale[:, None]
        dq = (c[..., None] * jac[..., 0, :] - s[..., None] * jac[..., 1, :]) / r2[..., None]
        j = torch.stack((dq, jac[..., 2, :]), dim=-2).numpy()
        if not np.isfinite(j).all():
            raise FloatingPointError("Nonfinite pendulum WM Jacobian")
        return j[..., :2], j[..., 2:3]


def _build(cfg, kind, seed, activation):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return _Net(kind, cfg["wm_width"], activation)


def _identity(cfg, data, kind, seed, activation):
    if kind not in ("standard", "multistep", "ccil") or activation not in ACTIVATIONS:
        raise ValueError(f"Unsupported B2 model {kind!r}, {activation!r}")
    return digest(["pendulum-b2-v1", original._experiment_id(cfg, kind, seed, data), activation])


def load(cfg, data, kind, seed, activation, out):
    """Read only a complete final checkpoint with the same training inputs."""
    out = Path(out)
    identity = _identity(cfg, data, kind, seed, activation)
    info = read_json(out / "fit.json")
    if (
        info["identity"] != identity
        or (info["kind"], info["activation"], info["seed"]) != (kind, activation, seed)
        or info["final"]["updates"] != cfg["wm_updates"]
        or info["selection"] != "last"
        or info["model_sha256"] != sha256(out / "model.pt")
        or info["curve_sha256"] != sha256(out / "learning.csv")
    ):
        raise ValueError("Mismatched or incomplete B2 fit")
    saved = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    if (
        saved["identity"] != identity
        or saved["kind"] != f"{kind}/{activation}"
        or saved["updates"] != cfg["wm_updates"]
    ):
        raise ValueError("Wrong B2 checkpoint or update count")
    net = _build(cfg, kind, seed, activation)
    net.load_state_dict(saved["weights"])
    if (
        not all(torch.isfinite(p).all() for p in net.state_dict().values())
        or torch.any(net.x_scale <= 0)
        or torch.any(net.y_scale <= 0)
    ):
        raise FloatingPointError("Invalid B2 weights or scales")
    return dynamics(pendulum, _World(net))


def fit(cfg, data, kind, seed, activation, out, logger):
    """Fit on CPU with the same full-permutation stream and Adam updates as 1A."""
    identity = _identity(cfg, data, kind, seed, activation)
    batch, budget, lr = cfg["batch"], cfg["wm_updates"], cfg["wm_lr"]
    if any(type(n) is not int or n < 1 for n in (batch, budget)) or not (
        np.isfinite(lr) and lr > 0
    ):
        raise ValueError("B2 requires a positive batch size, fixed update budget and learning rate")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "fit.json").exists():
        return load(cfg, data, kind, seed, activation, out)
    inputs, targets, contiguous, val = original._tensors(data, "cpu", False)
    steps = data["u"].shape[1]
    if kind == "multistep" and (
        type(cfg["unroll"]) is not int or not 2 <= cfg["unroll"] <= steps or not contiguous.any()
    ):
        raise ValueError("Invalid B2 multistep training windows or unroll length")
    net = _build(cfg, kind, seed, activation)
    net.normalize_from(inputs, targets)
    optim = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    sampler = torch.Generator().manual_seed(seed)
    noise = torch.Generator().manual_seed(seed + 1)
    pending = torch.empty(0, dtype=torch.long)
    n = len(inputs)
    interval = math.ceil(8 * steps / batch)
    intervals = math.ceil(budget / interval)
    curve, updates = [], 0
    restart = out / "resume.pt"
    if restart.is_file():
        last = torch.load(restart, map_location="cpu", weights_only=True)
        if last["identity"] != identity or last["device"] != "cpu":
            raise ValueError("B2 resume data, activation, settings or device changed")
        curve, updates = last["curve"], last["updates"]
        if (
            not 1 <= len(curve) <= intervals
            or updates != min(len(curve) * interval, budget)
            or updates != curve[-1]["updates"]
        ):
            raise ValueError("Inconsistent B2 restart update count")
        net.load_state_dict(last["weights"])
        optim.load_state_dict(last["optimizer"])
        sampler.set_state(last["sampler"])
        noise.set_state(last["noise"])
        pending = last["pending"]
    log = logger.callback("wm") if logger is not None else None
    for i in range(len(curve) + 1, intervals + 1):
        take = min(interval, budget - updates) * batch
        perm, pending = original._draw(take, n, sampler, pending)
        totals = inputs.new_zeros(4, dtype=torch.float64)
        for idx in perm.split(batch):
            features = net.inputs(inputs[idx])
            pred = net(features)
            truth = (targets[idx] - net.y_shift) / net.y_scale
            mse = (pred - truth).square().mean()
            extra = pred.new_zeros(())
            if kind == "ccil":
                extra = original._penalty(net, features, pred, noise)
            elif kind == "multistep":
                extra = original._unrolled(
                    net, inputs, targets, contiguous, idx, pred, cfg["unroll"]
                )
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
        row.update(original._validate(net, val))
        if not np.isfinite(list(row.values())).all():
            raise FloatingPointError(f"B2 {kind}/{activation} diverged at update {updates}")
        row.update(epoch=updates * batch / n, updates=updates, examples=updates * batch, lr=lr)
        curve.append(row)
        if i % 5 == 0 or i == intervals:
            original._save(
                restart,
                dict(
                    identity=identity,
                    device="cpu",
                    weights=net.state_dict(),
                    optimizer=optim.state_dict(),
                    sampler=sampler.get_state(),
                    pending=pending.clone(),
                    noise=noise.get_state(),
                    curve=curve,
                    updates=updates,
                ),
            )
            write_csv(out / "learning.csv", curve)
        if log is not None:
            log(updates, row.copy())
    if updates != budget:
        raise ArithmeticError("Incorrect B2 optimizer update count")
    write_csv(out / "learning.csv", curve)
    # A qualified kind prevents the archived ReLU-only loader from silently
    # interpreting these weights as the control model.
    original._save(
        out / "model.pt",
        dict(
            kind=f"{kind}/{activation}",
            weights=net.state_dict(),
            identity=identity,
            epoch=curve[-1]["epoch"],
            updates=updates,
        ),
    )
    write_json(
        out / "fit.json",
        dict(
            identity=identity,
            kind=kind,
            activation=activation,
            seed=seed,
            n_rows=n,
            n_blocks=len(data["x"]),
            validation_episodes=len(data["val_x"]),
            budget="updates",
            selection="last",
            final=curve[-1],
            model_sha256=sha256(out / "model.pt"),
            curve_sha256=sha256(out / "learning.csv"),
        ),
    )
    return load(cfg, data, kind, seed, activation, out)
