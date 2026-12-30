"""Conditional flow matching for a short sequence of actions."""

import torch
from torch import nn


class FlowPolicy(nn.Module):
    def __init__(self, examples):
        super().__init__()
        obs, chunks = (torch.as_tensor(a, dtype=torch.float32) for a in examples)
        self.shape = chunks.shape[1:]
        size = chunks[0].numel()

        # Keep the original data scales fixed when we later add corrections.
        self.register_buffer("center", obs.mean(0))
        self.register_buffer("scale", obs.std(0, correction=0).clamp_min(0.01))
        self.register_buffer("offset", chunks.mean((0, 1)))
        self.register_buffer("spread", chunks.std((0, 1), correction=0).clamp_min(0.001))

        self.context = nn.Sequential(nn.Linear(obs.shape[1], 128), nn.SiLU(), nn.Linear(128, 128))
        self.field = nn.Sequential(
            nn.Linear(128 + size + 1, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, size),
        )

    def velocity(self, context, x, t):
        inputs = torch.cat([context, x, t], dim=1)
        # A linear skip helps the network remove the starting noise.
        return self.field(inputs) - x

    def fit(self, examples, steps, lr=0.001, seed=1):
        """Continue from the current weights with a fresh Adam optimizer."""
        obs, chunks = (torch.as_tensor(a, dtype=torch.float32) for a in examples)
        obs = (obs - self.center) / self.scale
        actions = ((chunks - self.offset) / self.spread).flatten(1)
        rng = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        losses = []
        for _ in range(steps):
            i = torch.randint(len(obs), (256,), generator=rng)
            goal = actions[i]
            noise = torch.randn(goal.shape, generator=rng)
            t = torch.rand(len(i), 1, generator=rng)
            x = (1 - t) * noise + t * goal
            v = self.velocity(self.context(obs[i]), x, t)
            loss = (v - (goal - noise)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return losses

    @torch.no_grad()
    def sample(self, observations, generator, steps=12):
        """Euler integration from fresh Gaussian noise to an action chunk."""
        obs = torch.as_tensor(observations, dtype=torch.float32)
        context = self.context((obs - self.center) / self.scale)
        x = torch.randn((len(obs), *self.shape), generator=generator).flatten(1)
        for i in range(steps):
            t = torch.full((len(obs), 1), i / steps)
            x = x + self.velocity(context, x, t) / steps
        return (self.offset + self.spread * x.reshape(-1, *self.shape)).numpy()
