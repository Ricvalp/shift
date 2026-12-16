"""Double precision directional derivatives through both the source and correction."""

from dataclasses import dataclass

import numpy as np

from .linear import checked


@dataclass
class Rollout:
    psi: np.ndarray
    end: np.ndarray
    J: np.ndarray  # Psi_U
    D: np.ndarray  # E_U
    dh_psi: np.ndarray | None  # Psi_h hdot
    dh_end: np.ndarray | None  # E_h hdot

    @property
    def M(self):
        return checked(self.J.T @ self.J)

    @property
    def mixed(self):
        return checked(self.J.T @ self.dh_psi)


class Derivatives:
    """One-step function takes flat torch vectors and returns the full shifted history."""

    def __init__(self, step, h0, p0, p1, weights, device, jac_chunk, log):
        import torch

        if torch.is_inference_mode_enabled():
            raise RuntimeError("forward AD requires torch.inference_mode(False)")
        if isinstance(step, torch.nn.Module):
            if step.training or any(
                p.requires_grad or p.dtype != torch.float64 for p in step.parameters()
            ):
                raise ValueError("teacher module must be eval(), double() and frozen")
        self.device = device
        self.step = step
        self.h0, self.p0, self.p1 = (self.tensor(x) for x in (h0, p0, p1))
        self.dp = self.p1 - self.p0
        self.sqrt_w = self.tensor(np.sqrt(weights))
        self.jac_chunk = jac_chunk
        self.log = log
        self.log.update(model_calls=0, derivative_calls=0, derivative_directions=0)

    def tensor(self, x):
        import torch

        return torch.as_tensor(x, device=self.device, dtype=torch.float64)

    def _record(self, length, directions=0):
        self.log["model_calls"] += length
        self.log["derivative_calls"] += int(directions > 0)
        self.log["derivative_directions"] += directions

    def _advance(self, h, u):
        z = self.step(h, u)
        if z.shape != h.shape or z.dtype != h.dtype or z.device != h.device:
            raise ValueError("step must preserve flat history shape, device and float64")
        return z

    def prefix(self, s, tangent=False):
        import torch

        def replay(p):
            h = self.h0
            for u in p.unbind():
                h = self._advance(h, u)
            return h

        p = self.p0 if s == 0 else self.p1 if s == 1 else self.p0 + s * self.dp
        self._record(len(p), int(tangent))
        if tangent:
            return torch.func.jvp(replay, (p,), (self.dp,))
        return replay(p)

    def _stack(self, h, u):
        import torch

        stages = []
        for j, action in enumerate(u.unbind()):
            stages.append(torch.cat((h, action)) * self.sqrt_w[j])
            h = self._advance(h, action)
        return torch.cat([*stages, h])

    def values(self, h, u):
        """Independent primal evaluation for anchors, line search and final validation."""
        self._record(len(u))
        out = checked(self._stack(h, self.tensor(u)).detach().cpu().numpy())
        return out[: -len(h)], out[-len(h) :]

    def linearize(self, h, u, dh=None):
        import torch

        def directional(h_direction, u_direction):
            return torch.func.jvp(self._stack, (h, actions), (h_direction, u_direction))

        actions = self.tensor(u)
        n = actions.numel()
        dim = n + int(dh is not None)
        du = torch.eye(dim, n, device=h.device, dtype=h.dtype).reshape(dim, *actions.shape)
        dhs = h.new_zeros((dim, h.numel()))
        if dh is not None:
            dhs[-1] = dh
        # The final seed, when present, gives both mixed products in a single pass.
        # Chunk over directions, never over the causal time dimension.
        derivatives = []
        primal = None
        for start in range(0, dim, self.jac_chunk):
            sl = slice(start, start + self.jac_chunk)
            self._record(len(u), len(du[sl]))
            values, tangents = torch.vmap(directional)(dhs[sl], du[sl])
            if primal is None:
                primal = values[0]
            derivatives.append(tangents)
        all_rows = checked(torch.cat([primal[None], *derivatives]).detach().cpu().numpy().T)
        f = all_rows[:, 0]
        jac = all_rows[:, 1 : n + 1]
        m = len(h)
        return Rollout(
            f[:-m],
            f[-m:],
            jac[:-m],
            jac[-m:],
            all_rows[:-m, -1] if dh is not None else None,
            all_rows[-m:, -1] if dh is not None else None,
        )
