"""Explicit researcher-run diagnostics for E1–E3. Includes physical replay and local solves."""

from collections import defaultdict
from decimal import Decimal as D
from decimal import localcontext

import numpy as np
import pytest

from experiments.boundary import local_fixture as fixture
from experiments.boundary import scaling
from experiments.boundary.local_derivatives import (
    SCALE,
    coefficients,
    directions,
    step_hessians,
    tape,
)
from experiments.boundary.local_fresh import projections, statistics
from experiments.boundary.methods import Window, model
from rechunk.io import read_json
from rechunk.recovery import pendulum


def test_support_uses_analytic_extrema_not_sample_maximum():
    a = fixture.interval_support(-2, -1, 0.25)
    assert a["probe_labels"] and not a["probe_vertical"]
    assert a["labels_only_minimum"] == a["vertical_minimum"] == 0.0
    X, p = fixture.decimal_law("uniform", 32)
    assert float(max(X)) / 2 < fixture.interval_support(-1, 1, 0.0)["h"]
    assert abs(sum(p) - 1) < D("1e-20")


@pytest.mark.parametrize(
    "law,n,method,power,target",
    [
        ("uniform", 32, "cleared", 4, 1 / 15),
        ("uniform", 64, "larger", 4, 1 / 15),
        ("two", 2, "cleared", 4, 0.5),
        ("two", 2, "zero_pair", 4, 0.0),
        ("two", 2, "one_sided", 2, 0.25),
        ("three", 3, "cleared", 4, 0.25),
        ("three", 3, "qp", 4, 7 / 180),
        ("three", 3, "witness", 4, 7 / 180),
    ],
)
def test_atom_and_continuous_predictions(law, n, method, power, target):
    offsets = np.zeros((n, 2))
    if method == "qp":
        q = fixture.fixture_qp([-1, 0, 1])
        assert q["ok"] and q["coefficient"] == pytest.approx(target, abs=1e-12)
        offsets = q["v"] - q["v"][-1]
    if method == "witness":
        offsets[:2] = np.array([[7 / 20], [11 / 40]])
    with localcontext() as ctx:
        ctx.prec = 64
        X, p = fixture.decimal_law(law, n)
        eps = D(2) ** -16
        reference = fixture.decimal_cell(X, p, eps, method, offsets)
    assert reference["feasible"]
    assert float(reference["E"] / eps**power) == pytest.approx(target, abs=3e-4)
    if method == "zero_pair":
        assert abs(reference["E"]) < D("1e-60")
    if law == "uniform":
        pred = 5 / 3 if method == "cleared" else 14 / 3
        assert float(reference["deformation"] / eps**2) == pytest.approx(pred, abs=0.02)
    e = float(eps)
    x = e * np.asarray(X, dtype=float)
    measured = fixture.generic_cell(x, e, method, float(fixture._initial(eps, method)), 16, offsets)
    np.testing.assert_allclose(measured["t"], reference["t"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(measured["best"], np.minimum(0, reference["free"]), atol=1e-13)
    prob = np.outer(np.asarray(p, dtype=float), np.asarray(p, dtype=float))
    assert np.sum(prob * measured["gaps"]) / e**power == pytest.approx(target, abs=4e-4)
    assert np.diag(measured["gaps"]).tolist() == [0.0] * n


def test_two_substep_hessian_and_discrete_adjoint():
    q = np.array([0.7, 2.1])
    u = np.linspace(-0.75, 2.0, 8)
    z = np.r_[q, u[0]]

    def jac(x):
        a, b = pendulum.exact_jac(x[:2], x[2:])
        return np.c_[a, b]

    h = 2e-5
    finite = np.stack([(jac(z + h * v) - jac(z - h * v)) / (2 * h) for v in np.eye(3)], axis=-1)
    np.testing.assert_allclose(finite, step_hessians(q, u[0]), rtol=2e-5, atol=1e-10)
    r = tape(q[None], u[None])
    H, F = r.second()
    diff = np.linspace(-1, 1, len(H))
    dual = np.array([1.37, -0.3])
    adjoint = r.curvature(diff[None], dual[None])[0]
    direct = np.einsum("i,ijk->jk", diff, H) + np.einsum("i,ijk->jk", dual, F)
    np.testing.assert_allclose(adjoint, direct[2:, 2:], rtol=1e-10, atol=1e-12)
    w = Window(model(), q, u[:, None])
    np.testing.assert_allclose(r.end[0], w.nominal / SCALE, atol=1e-14)
    np.testing.assert_allclose(r.endpoint[0, :, 2:], w.blocks().J, atol=1e-14)
    c = coefficients(q, u, w.blocks())
    assert c["ok"], (c["fd"], c["checks"])


def test_vectorized_free_and_complete_product():
    q = np.array([0.65, 0.3])
    u = np.linspace(-1.0, 1.0, 16)[:, None]
    e = 1e-5
    w = Window(model(), q, u, options=scaling.precision(e, True))
    x = q + e * directions(4, [0.0, 0.0]) * SCALE
    calls = defaultdict(int)
    labels, _ = scaling._labels(w, "lift", q, x, np.zeros(2), None, e, True, calls)
    assert labels["ok"].all(), labels["reason"]
    pairs = projections(labels, w.nominal / SCALE, w.options, calls, 10.0)
    assert statistics(pairs)["pairs_ok"] == 16, pairs["reason"]
    assert np.max(abs(pairs["actions"])) < 3 and pairs["free_interior"].all()
    assert np.diag(pairs["excess"]).tolist() == [0.0] * 4
    labels["ok"][1] = False
    sparse = statistics(projections(labels, w.nominal / SCALE, w.options, calls, 10.0))
    assert sparse["pairs_ok"] == 9 and sparse["eerd"] is None


def test_isolated_fixture_stage(tmp_path):
    scaling.run("fixture", tmp_path, pilot=True)
    rows = read_json(tmp_path / "scales.json")["rows"]
    assert all(
        not r["available"] for r in rows if r["law"] == "uniform" and r["method"] == "uncleared"
    )
    scaling.report([tmp_path], tmp_path / "report", figures=False)
    assert (tmp_path / "report/scaling.csv").is_file()
