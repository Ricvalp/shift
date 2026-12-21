"""One-step and geometry-aware multi-step models of compliant planar pushing."""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..io import atomic, digest, write_csv, write_json
from . import pushing as p

KINDS = ("standard", "multistep")


def _rotate(v, angle):
    """Apply a CCW rotation to vectors with arbitrary leading dimensions."""
    c, s = angle.cos(), angle.sin()
    x, y = v.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), -1)


class PushingNet(nn.Module):
    """Analytic pusher translation, learned object motion, no exact contact calls."""

    def __init__(self, kind, width):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown pushing model {kind!r}")
        self.kind = kind
        self.register_buffer("centers", torch.tensor(p.CENTERS, dtype=torch.get_default_dtype()))
        self.register_buffer("scale", torch.tensor(p.STATE_SCALE, dtype=torch.get_default_dtype()))
        if kind == "multistep":
            # Two independent learned attenuations for translation and rotation
            # in free motion, for both average and final velocity.
            self.free = nn.Parameter(torch.ones(2, 2))
            inputs = 7 + 2 * len(p.CENTERS)
        else:
            inputs = 11
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 6),
        )

    def _object(self, x, u):
        angle = x[..., p.ANGLE]
        velocity = x[..., 5:]
        if self.kind == "standard":
            # Raw lab-frame residual. Embed the angle continuously while
            # retaining unwrapped output angles for transport.
            features = torch.cat(
                (
                    x[..., :4] / self.scale[:4],
                    torch.stack((angle.sin(), angle.cos()), -1),
                    velocity / self.scale[5:],
                    u / p.ACTION_LIMIT,
                ),
                -1,
            )
            motion, change = self.net(features).chunk(2, dim=-1)
            return motion * self.scale[5:], velocity + change * self.scale[5:]

        # Object-relative coordinates remove the absolute pose exactly.
        pos = _rotate(x[..., :2] - x[..., 2:4], -angle)
        cmd = _rotate(u, -angle)
        vel = _rotate(velocity[..., :2], -angle)
        omega = velocity[..., 2]
        # Forecast relative proximity over the command interval at constant
        # velocity. All inputs are current observables or known geometry.
        end = _rotate(pos + p.DT * (cmd - vel), -omega * p.DT)
        rel = torch.stack((pos, end), -2).unsqueeze(-2) - self.centers
        gaps = (rel.square().sum(-1) + 1e-18).sqrt().flatten(-2) - p.RADIUS - p.PUSHER_RADIUS
        gate = torch.logsumexp(-gaps / 0.0025, -1, keepdim=True).sigmoid()
        features = torch.cat(
            (
                pos / self.scale[:2],
                vel / self.scale[5:7],
                omega.unsqueeze(-1) / self.scale[7],
                cmd / p.ACTION_LIMIT,
                (gaps / 0.008).tanh(),
            ),
            -1,
        )
        motion, change = (gate * self.net(features)).chunk(2, dim=-1)
        attenuation = self.free.sigmoid()
        attenuation = torch.cat((attenuation[:, :1], attenuation), dim=-1)

        def lab(residual):
            return torch.cat((_rotate(residual[..., :2], angle), residual[..., 2:]), -1)

        return (
            velocity * attenuation[0] + lab(motion) * self.scale[5:],
            velocity * attenuation[1] + lab(change) * self.scale[5:],
        )

    def forward(self, x, u):
        average, final = self._object(x, u)
        return torch.cat((x[..., :2] + p.DT * u, x[..., 2:5] + p.DT * average, final), -1)


class FrozenModel:
    """Full precision for the solver, including gradients with respect to inputs."""

    def __init__(self, net):
        self.net = net.to("cpu", torch.float64).eval().requires_grad_(False)

    @staticmethod
    def _tensors(x, u):
        x, u = p._inputs(x, u)
        return torch.from_numpy(x.copy()), torch.from_numpy(u.copy())

    @staticmethod
    def _result(value):
        array = value.detach().cpu().numpy()
        if not np.isfinite(array).all():
            raise FloatingPointError("Nonfinite learned pushing output")
        return array

    @torch.no_grad()
    def step(self, x, u):
        return self._result(self.net(*self._tensors(x, u)))

    def jac(self, x, u):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Disable inference mode to compute pushing Jacobians")
        x, u = self._tensors(x, u)
        # Vectorize over examples, never take cross-batch Jacobians.
        jac = torch.func.jacrev(self.net, argnums=(0, 1))
        a, b = torch.vmap(jac)(x.reshape(-1, 8), u.reshape(-1, 2))
        return self._result(a.reshape(*x.shape, 8)), self._result(b.reshape(*x.shape, 2))


def _predict(net, states, actions, recursive):
    """One-step teacher forcing or autonomous prediction on the same commands."""
    if not recursive:
        return net(states[:, :-1], actions)
    x = states[:, 0]
    predicted = []
    for u in actions.unbind(1):
        x = net(x, u)
        predicted.append(x)
    return torch.stack(predicted, 1)


def _error(net, pred, target):
    # The pusher trajectory is known. Exclude its two trivial zero residuals.
    diff = pred[..., 2:] - target[..., 2:]
    angle = diff[..., 2:3]
    pose_error = torch.atan2(angle.sin(), angle.cos())
    return torch.cat((diff[..., :2], pose_error, diff[..., 3:]), -1) / net.scale[2:]


def _windows(states, actions, horizon):
    # Each window is contained in an episode. Adjacent windows can overlap.
    return (
        states.unfold(1, horizon + 1, 1).transpose(-1, -2),
        actions.unfold(1, horizon, 1).transpose(-1, -2),
    )


@torch.no_grad()
def _validate(net, windows):
    x, u = windows
    errors = []
    for xb, ub in zip(x.flatten(0, 1).split(512), u.flatten(0, 1).split(512), strict=True):
        errors.append(_error(net, _predict(net, xb, ub, True), xb[:, 1:]))
    errors = torch.cat(errors, dim=0)
    if not torch.isfinite(errors).all():
        raise FloatingPointError("Nonfinite pushing validation")
    physical = errors * net.scale[2:]
    return {
        "validation_rmse": errors.square().mean().sqrt().item(),
        "one_step_rmse": errors[:, 0].square().mean().sqrt().item(),
        "endpoint_rmse": errors[:, -1].square().mean().sqrt().item(),
        "endpoint_position_m": physical[:, -1, :2].norm(dim=-1).mean().item(),
        "endpoint_angle_rad": physical[:, -1, 2].abs().mean().item(),
    }


def _check_data(cfg, data):
    for k in ("wm_width", "wm_batch", "wm_steps", "wm_eval_every", "wm_horizon"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    if not math.isfinite(cfg["wm_lr"]) or cfg["wm_lr"] <= 0:
        raise ValueError("Invalid pushing model learning rate")
    for prefix in ("", "val_"):
        x, u = data[prefix + "x"], data[prefix + "u"]
        if (
            u.ndim != 3
            or u.shape[-1] != 2
            or u.shape[0] < 1
            or x.shape != (u.shape[0], u.shape[1] + 1, 8)
            or u.shape[1] < cfg["wm_horizon"]
        ):
            raise ValueError("Expected complete pushing episodes of sufficient length")
        if (
            not np.isfinite(x).all()
            or not np.isfinite(u).all()
            or np.max(np.abs(u)) > p.ACTION_LIMIT
        ):
            raise ValueError("Invalid pushing trajectory")


def _build(kind, width, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return PushingNet(kind, width).float()


def _identity(cfg, data, seed, kind):
    arrays = {}
    for key in ("x", "u", "val_x", "val_u"):
        a = np.ascontiguousarray(data[key])
        arrays[key] = (a.shape, a.dtype.str, hashlib.sha256(a).hexdigest())
    return digest([kind, seed, {k: cfg[k] for k in p.DEFAULTS}, arrays])


def _save(path, value):
    with atomic(path) as tmp:
        torch.save(value, tmp)


def fit(cfg, data, kind, seed, device, out, log):
    """Fit on the same windows for both losses. Select by held-out rollout RMSE."""
    _check_data(cfg, data)
    if kind == "multistep" and cfg["wm_horizon"] < 2:
        raise ValueError("The multi-step model requires wm_horizon >= 2")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    identity = _identity(cfg, data, seed, kind)
    net = _build(kind, cfg["wm_width"], seed).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["wm_lr"])

    def windows(prefix):
        states, actions = (
            torch.as_tensor(data[prefix + k], device=device, dtype=torch.float32)
            for k in ("x", "u")
        )
        return _windows(states, actions, cfg["wm_horizon"])

    train_x, train_u = windows("")
    val = windows("val_")
    count, width = train_u.shape[:2]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best = None
    curve = []
    restart = out / "resume.pt"
    if restart.is_file():
        saved = torch.load(restart, map_location="cpu", weights_only=True)
        if saved["identity"] != identity or saved["device"] != str(device):
            raise ValueError("Pushing resume data, settings or device changed")
        net.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        gen.set_state(saved["sampler"])
        curve, best = saved["curve"], saved["best"]
    total, norms, since = 0.0, 0.0, 0
    first = curve[-1]["step"] + 1 if curve else 1
    for step in range(first, cfg["wm_steps"] + 1):
        ids = torch.randint(count * width, (cfg["wm_batch"],), generator=gen).to(device)
        idx = (ids // width, ids % width)
        x, u = train_x[idx], train_u[idx]
        opt.zero_grad(set_to_none=True)
        pred = _predict(net, x, u, kind == "multistep")
        loss = _error(net, pred, x[:, 1:]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite pushing training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total, norms, since = total + loss.item(), norms + norm.item(), since + 1
        if step == 1 or step % cfg["wm_eval_every"] == 0 or step == cfg["wm_steps"]:
            net.eval()
            metrics = {
                "loss": total / since,
                "grad_norm": norms / since,
                "lr": cfg["wm_lr"],
                "windows": step * cfg["wm_batch"],
                **_validate(net, val),
            }
            record = {"step": step, **metrics}
            if best is None or metrics["validation_rmse"] < best["metrics"]["validation_rmse"]:
                best = {"metrics": record, "weights": deepcopy(net.state_dict())}
            curve.append(record)
            _save(
                restart,
                {
                    "identity": identity,
                    "device": str(device),
                    "weights": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "sampler": gen.get_state(),
                    "curve": curve,
                    "best": best,
                },
            )
            if log is not None:
                log(step, metrics)
            net.train()
            total, norms, since = 0.0, 0.0, 0
    _save(
        out / "model.pt",
        {
            "identity": identity,
            "kind": kind,
            "width": cfg["wm_width"],
            "step": best["metrics"]["step"],
            "weights": best["weights"],
        },
    )
    write_csv(out / "learning.csv", curve)
    write_json(
        out / "validation.json",
        {
            "identity": identity,
            "seed": seed,
            "best": best["metrics"],
            "criterion": "min validation_rmse",
            "horizon": cfg["wm_horizon"],
            "kind": kind,
        },
    )
    return load(cfg, kind, out)


def load(cfg, kind, out):
    saved = torch.load(Path(out) / "model.pt", map_location="cpu", weights_only=True)
    if saved["kind"] != kind or saved["width"] != cfg["wm_width"]:
        raise ValueError("Incompatible pushing checkpoint")
    net = _build(kind, cfg["wm_width"], 0)
    net.load_state_dict(saved["weights"])
    if not all(torch.isfinite(value).all() for value in net.state_dict().values()):
        raise FloatingPointError("Nonfinite pushing model weights")
    return FrozenModel(net)
