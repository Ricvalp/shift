"""One-step DisturbedAction adaptation, with observation-shift constraints only."""

import numpy as np
from scipy.optimize import least_squares
import torch


def predecessor(net, h, action, successor, cfg):
    """Solve for the five older coordinates. Current pose and previous command are fixed."""
    device = next(net.parameters()).device

    def tensor(v):
        return torch.as_tensor(v, device=device, dtype=torch.float64)

    tail, u, y = tensor(h[5:]), tensor(action), tensor(successor[5:10])

    def residual(old):
        return net(torch.cat((old, tail)), u)[5:10] - y

    def checked(t):
        values = t.detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite predecessor solve")
        return values

    def jac(x):
        return checked(torch.func.jacrev(residual)(tensor(x)))

    opt = least_squares(
        lambda x: checked(residual(tensor(x))),
        h[:5],
        jac=jac,
        method="trf",
        max_nfev=cfg["ccil_nfev"],
        bounds=(h[:5] - cfg["ccil_radius"], h[:5] + cfg["ccil_radius"]),
        ftol=1e-12,
        gtol=1e-12,
        xtol=1e-12,
    )
    singular = np.linalg.svd(opt.jac, compute_uv=False)
    return np.r_[opt.x, h[5:]], dict(
        success=bool(opt.success),
        status=int(opt.status),
        message=opt.message,
        derivative_calls=opt.njev,
        model_calls=opt.nfev + opt.njev,
        shift_inf=max(abs(opt.x - h[:5])),
        spectrum=singular,
        rank=int((singular > cfg["solver"]["rank_rtol"] * singular[0]).sum()),
        optimality=opt.optimality,
    )
