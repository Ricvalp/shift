"""Non-scientific CLI, accounting, and W&B transport fixtures."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rechunk import tracking
from rechunk.__main__ import parser
from rechunk.artifacts import receipt, transaction
from rechunk.io import write_json
from rechunk.recovery import cli, pendulum, pushing, telemetry


@pytest.mark.parametrize("name,module,n", [("pendulum", pendulum, 61), ("pushing", pushing, 3)])
def test_full_grid_and_inert_plan(tmp_path, name, module, n, capsys):
    out = tmp_path / "absent"
    a = parser().parse_args(
        ["recovery", name, "--plan", "--profile", "full", "--out", str(out), "--wandb", "online"]
    )
    a.func(a)
    assert "0 exact" in capsys.readouterr().out
    assert not out.exists()
    grid = dict(cli.cells(name, cli.resolve(a, module)))
    assert len(grid) == n
    if name == "pendulum":
        assert {k.get("count") for k in grid.values()} == {None, 8, 20, 50, 80, 500}
        assert grid["standard-n80-random"]["noise"] == "random"


@pytest.mark.parametrize(
    "config",
    [
        {"policy_batch": 3},
        {"K": 9},
        {"wm_horizon": 1},
        {"train_times": [95]},
        {"phases": {"a": 1.2}},
        {"solver": {"rank_margin": 0}},
        {"offsets": [0.1]},
    ],
)
def test_bad_pushing_protocol_stops_before_output(tmp_path, config):
    file = tmp_path / "cfg.json"
    write_json(file, config)
    out = tmp_path / "out"
    a = parser().parse_args(
        ["recovery", "pushing", "--plan", "--out", str(out), "--config", str(file)]
    )
    with pytest.raises(ValueError):
        a.func(a)
    assert not out.exists()


def test_mirror_and_replay_are_isolated_from_scientific_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tracking, "preflight", lambda mode: None)
    events = []

    class Run:
        id = "sample"

        def log(self, values):
            events.append(values)

        def define_metric(self, *args, **kwargs):
            pass

        def finish(self, exit_code):
            assert exit_code == 0

    def init(**kwargs):
        assert kwargs["mode"] == "offline"
        return Run()

    def video(path, format):
        assert format == "gif" and Path(path).suffix == ".gif"
        return "motion"

    sdk = SimpleNamespace(
        init=init, Settings=lambda **kw: kw, Image=lambda path: "image", Video=video
    )
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    out = tmp_path / "study"
    record = dict(
        experiment="pendulum",
        profile="pilot",
        cell="exact",
        cells={"exact": {"kind": "exact"}},
        cfg={},
        group="group",
        seed=0,
        device="cpu",
        code="source",
        dependencies={},
    )
    with (
        transaction(out, "id", record, {}, False),
        telemetry.session("offline", "pendulum", out, "group", "exact", record) as logger,
    ):
        logger.callback("wm")(100, {"loss": 0.1})
        logger.movie("stub", {"A": np.zeros((2, 2)), "B": np.ones((2, 2))}, comparison=("A", "B"))
    assert events == [
        {"wm/update": 100.0, "wm/loss": 0.1},
        {"motion/stub": "motion", "frames/stub": "image"},
    ]
    original = receipt(out, "id")
    telemetry.publish(out, "offline")
    assert events[2:] == events[:2]
    assert receipt(out, "id") == original
