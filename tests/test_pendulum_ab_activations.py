"""B2 scalar activation and artifact checks on invented tensors and files only."""

import numpy as np
import pytest

from rechunk.io import sha256, write_json
from rechunk.recovery import pendulum

torch = pytest.importorskip("torch")
from experiments.pendulum_ab import activations as ab  # noqa: E402


@pytest.mark.parametrize("name", ab.ACTIVATIONS)
def test_scalar_activation_slope(name):
    x = torch.tensor([[-100, -20.5, -0.5], [0, 0.3, 25.0]], dtype=torch.float64, requires_grad=True)
    y = ab._activate(name, x)
    slope = ab._derivative(name, x, y).to(x.dtype)
    reference = torch.autograd.grad(y.sum(), x)[0]
    torch.testing.assert_close(slope, reference, rtol=1e-13, atol=1e-15)
    assert torch.isfinite(y).all()
    if name == "softplus":
        assert y[-1, -1].item() > x[-1, -1].item()
    if name == "relu":
        assert slope[-1, 0] == 0


def test_b2_identity_and_corruption_guard(tmp_path, monkeypatch):
    cfg = dict(pendulum.DEFAULTS, wm_updates=9)
    data = {"rows": np.array([4.0, 2.0])}
    keys = {a: ab._identity(cfg, data, "standard", 7, a) for a in ab.ACTIVATIONS}
    assert len(set(keys.values())) == 4
    with pytest.raises(ValueError, match="Unsupported"):
        ab._identity(cfg, data, "bc", 7, "relu")
    with pytest.raises(ValueError, match="Unsupported"):
        ab._identity(cfg, data, "standard", 7, "typo")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unverified checkpoint"))
    (tmp_path / "model.pt").write_bytes(b"fixture")
    (tmp_path / "learning.csv").write_bytes(b"curve")
    write_json(
        tmp_path / "fit.json",
        dict(
            identity=keys["silu"],
            kind="standard",
            activation="silu",
            seed=7,
            final={"updates": 9},
            selection="last",
            model_sha256=sha256(tmp_path / "model.pt"),
            curve_sha256=sha256(tmp_path / "learning.csv"),
        ),
    )
    for kind, seed, name in (("standard", 7, "relu"), ("ccil", 7, "silu"), ("standard", 8, "silu")):
        with pytest.raises(ValueError, match="Mismatched"):
            ab.load(cfg, data, kind, seed, name, tmp_path)
    (tmp_path / "model.pt").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Mismatched"):
        ab.load(cfg, data, "standard", 7, "silu", tmp_path)
