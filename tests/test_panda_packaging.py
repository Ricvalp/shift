"""Pure packaging and argument checks. The core suite needs no robot dependencies."""

from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from experiments.panda.__main__ import DATA, arguments


def test_panda_cli_defaults_and_explicit_stages():
    with pytest.raises(SystemExit):
        arguments([])
    with pytest.raises(SystemExit):
        arguments(["train", "--steps", "0", "--out", "demo"])
    with pytest.raises(SystemExit):
        arguments(["evaluate", "--out", "demo"])
    train = arguments(["train", "--out", "demo"])
    assert train.wandb == "disabled" and train.workspace == "demo"
    assert train.data.is_file() and train.data == DATA / "panda.npz"
    assert train.out == Path("demo") and train.steps == 4000
    collect = arguments(["collect", "--out", "data"])
    assert collect.seed != train.eval_seed and collect.episodes == 64


def test_panda_mjcf_is_self_contained():
    with ZipFile(DATA / "scene.zip") as scene:
        names = set(scene.namelist())
        assert {"LICENSE-panda", "LICENSE-playground", "SOURCES.md", "mjx_single_cube.xml"} <= names
        for path in names:
            if path.endswith(".xml"):
                tree = ElementTree.fromstring(scene.read(path))
                for element in tree.iter("include"):
                    assert element.attrib["file"] in names
                for element in tree.iter("mesh"):
                    assert "assets/" + element.attrib["file"] in names
