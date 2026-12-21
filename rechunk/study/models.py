"""Differentiable normalized history dynamics and conditional flow policy."""

import math
import numpy as np
import torch
from torch import nn
from .coordinates import Scale


class World(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(14, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 5),
        )

    def forward(self, h, u):
        current = h[..., 5:10]
        new = current + self.net(torch.cat([h, u], -1))
        return torch.cat([current, new, u], -1)


class Flow(nn.Module):
    def __init__(self, H, width, heads, ff, encoder, blocks, obs_dim=12):
        super().__init__()
        self.horizon = H
        self.obs = nn.Sequential(nn.Linear(obs_dim, encoder), nn.SiLU(), nn.Linear(encoder, width))
        self.inp = nn.Linear(2, width)
        self.pos = nn.Parameter(torch.randn(1, H, width) * 0.02)
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(1000), width // 2)))
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        # Non-causal, bidirectional attention. Build layers individually for independent initialization.
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, heads, ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(blocks)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, z, t, h):
        phi = t.reshape(-1, 1) * self.freq
        cond = self.obs(h) + self.time(torch.cat([phi.cos(), phi.sin()], -1))
        x = self.inp(z) + self.pos + cond[:, None, :]
        for layer in self.layers:
            x = layer(x)
        return self.out(x)


def build(cfg, wm=False):
    return World(cfg["wm_width"]) if wm else Flow(cfg["H"], **cfg["architecture"])


def frozen(path, cfg, device, wm=False):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = build(cfg, wm)
    net.load_state_dict(ck["weights" if wm else "ema"])
    net.eval().requires_grad_(False)
    if wm:
        net.double()
    return net.to(device), Scale.load(ck["scale"])


@torch.no_grad()
def sample(net, scale, raw_h, keys, heun):
    """One explicit independent CPU noise stream per case, independent of batching."""
    if len(raw_h) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("One distinct noise ID per history required")
    device = net.pos.device
    # PCG64 consumes all bits of the stream ID, including on CPU.
    initial = np.stack(
        [np.random.default_rng(k).standard_normal((net.horizon, 2), dtype=np.float32) for k in keys]
    )
    x = torch.as_tensor(initial, device=device)
    h = torch.as_tensor(scale.h(raw_h), dtype=x.dtype, device=device)
    dt = 1 / heun
    for i in range(heun):
        t = torch.full((len(x),), i / heun, device=device)
        v = net(x, t, h)
        x = x + 0.5 * dt * (v + net(x + dt * v, t + dt, h))
    out = scale.a(x.cpu().numpy(), inv=True)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite policy samples")
    return out


@torch.no_grad()
def rollout(net, h, u):
    """Normalized batched or single history and commands. Include initial history."""
    p = next(net.parameters())
    x, actions = (torch.as_tensor(a, device=p.device, dtype=p.dtype) for a in (h, u))
    result = [x]
    for a in actions.unbind(-2):
        x = net(x, a)
        result.append(x)
    y = torch.stack(result, -2).cpu().numpy()
    if not np.isfinite(y).all():
        raise FloatingPointError("Nonfinite world-model trajectory")
    return y
