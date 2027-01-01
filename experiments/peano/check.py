"""Allocated-node smoke test using only synthetic arrays. No simulator, policy or tracker."""

import os

from .worker import _configure, parallel


def _client(index):
    _configure({"device": "cuda", "project": "shift"})
    import torch

    device = torch.device("cuda:0")
    x = torch.eye(64, device=device, dtype=torch.float64)
    if not torch.equal((index + 1) * x @ x, (index + 1) * x):
        raise RuntimeError(f"Incorrect GPU matrix product in process {index}")
    # Check the deterministic attention backward kernel on synthetic data.
    # No model, optimizer, dataset or parameter updates are involved.
    q = torch.ones((8, 4, 16, 32), device=device, requires_grad=True)
    a = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    a.sum().backward()
    torch.testing.assert_close(a, torch.ones_like(q))
    torch.testing.assert_close(q.grad, torch.ones_like(q))
    print(f"GPU client {index} OK", flush=True)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run with sbatch hpc/peano/check.sbatch on Peano")
    from rechunk.doctor import doctor

    doctor(device="cuda:0", wandb=True)
    parallel(_client, [(f"client-{i}", (i,)) for i in range(4)])
    print("All four CUDA clients passed.", flush=True)
