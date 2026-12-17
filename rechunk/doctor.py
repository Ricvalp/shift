"""Offline dependency inspection. CUDA allocation requires an explicit --device cuda:0."""

import argparse
import os
import sys

from .io import ROOT, versions


def doctor(device="cpu", push=False, wandb=False):
    installed = versions()
    print(sys.executable, installed)
    expected = ["requirements.txt"]
    if push:
        expected.append("requirements-pusht.txt")
    missing = []
    for line in ["torch==2.7.1"] + [
        s for f in expected for s in (ROOT / f).read_text().splitlines() if "==" in s
    ]:
        name, version = line.split("==")
        if name in installed and str(installed[name]).split("+")[0] != version:
            missing.append(line)
    if installed["python"] != "3.11.11":
        print("Reference runtime is Python 3.11.11. Version differences enter run IDs.")
    if missing:
        raise SystemExit(f"Unmet pins: {missing}")
    if wandb:
        from .tracking import check_install

        print("W&B SDK", check_install())
    if device == "cuda:0":
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable inside this allocation")
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm_{major}{minor}"
        print(
            torch.__version__,
            torch.version.cuda,
            torch.cuda.get_device_name(device),
            arch,
            torch.cuda.get_arch_list(),
            "visible",
            os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        if arch not in torch.cuda.get_arch_list():
            raise SystemExit("Use a build with native support for this accelerator")
        a = torch.eye(4, device=device, dtype=torch.float64)
        if not torch.equal(a @ a, a):
            raise SystemExit("CUDA matmul check failed")
        print("CUDA matmul OK")


def arguments(p):
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--push", action="store_true")
    p.add_argument(
        "--wandb", action="store_true", help="Check the optional SDK without starting it"
    )
    p.set_defaults(func=lambda a: doctor(a.device, a.push, a.wandb))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    arguments(parser)
    args = parser.parse_args()
    args.func(args)
