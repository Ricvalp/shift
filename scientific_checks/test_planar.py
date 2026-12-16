"""Researcher only. Requires CPU torch, NumPy and SciPy. No dataset or GPU."""

import numpy as np
import pytest

from rechunk.io import ROOT, read_json
from rechunk.planar.plant import clearance, reference, route
from rechunk.planar.study import (
    affine_check,
    cases,
    is_figure,
    plant_from,
    prefix,
    replay,
    teacher,
    validate,
)


@pytest.fixture
def cfg():
    cfg = read_json(ROOT / "configs" / "planar.json")
    validate(cfg)
    return cfg


@pytest.mark.parametrize("name", ["upper", "lower"])
def test_demonstrations_and_two_arrivals(cfg, name):
    plant = plant_from(cfg)
    ref = reference(cfg, plant, name)
    assert ref["valid"], ref["checks"]
    assert len(ref["forces"]) == 160
    assert ref["checks"]["clearance_m"] >= 0.03
    assert ref["checks"]["route"] == name
    np.testing.assert_array_equal(ref["h"][1:, -2:], ref["forces"])
    np.testing.assert_array_equal(ref["h"][1:, :4], ref["h"][:-1, 4:8])
    arrivals = []
    for case in cases(cfg):
        if not case["arrival"] or case["demo"] != name:
            continue
        p = prefix(cfg, plant, ref, case)
        assert not p["failures"] and not p["checks"]["saturated"]
        np.testing.assert_allclose(
            p["checks"]["velocity_m_s"],
            [case["arrival"] * cfg["arrival_offset_m"] / plant.dt, 0],
            atol=1e-11,
        )
        arrivals.append(p["h"][-1])
    a, b = arrivals
    np.testing.assert_allclose(a[4:8], b[4:8], atol=1e-12)
    assert not np.allclose(a[-2:], b[-2:])


def test_segments_and_crossings():
    for points in ([[-1.0, 0.2], [1.0, 0.2]], [[-1.0, 0.25], [1.0, 0.25]]):
        report = clearance(points, 0.25)
        assert report["node_clearance_m"] > 0 and report["collision"]
        assert route(points, True)["route"] == "collision"
    repeated = [[-1.0, -0.5], [0.0, -0.5], [0.0, -0.5], [1.0, -0.5]]
    assert not clearance(repeated, 0.25)["collision"]
    assert route(repeated, False)["route"] == "lower"
    assert route([[1.0, 0.4], [-1.0, 0.4], [1.0, 0.4]], False)["ambiguous_crossing"]


def test_affine(cfg):
    comparison = affine_check(cfg)
    assert comparison["passed"], comparison


def test_planar_tighter_nonlinear(cfg):
    spec = next(c for c in cases(cfg) if is_figure(cfg, c))
    plant = plant_from(cfg)
    ref = reference(cfg, plant, spec["demo"])
    p = prefix(cfg, plant, ref, spec)["applied"]
    results = []
    for strict in (False, True):
        config = {**cfg, "strict": strict}
        r = teacher(config, plant, ref, spec["t"], p, "lift")
        assert r.ok, r.diagnostics
        assert r.diagnostics["rank"] == 6 and r.diagnostics["nullity"] == 10
        assert [s["s"] for s in r.samples] == cfg["homotopy_grid"]
        physical = replay(config, plant, ref, spec["t"], p, r.u * plant.force_scale)
        assert physical["checks"]["feasible"], physical["checks"]
        np.testing.assert_array_equal(
            physical["checks"]["endpoint_residual"][[2, 3, 6, 7, 8, 9]], 0
        )
        results.append(r.u)
    np.testing.assert_allclose(*results, atol=1e-5, rtol=0)
