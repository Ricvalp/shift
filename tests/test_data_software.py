"""Artificial metadata, archive bytes and index arrays only."""

import argparse
import zipfile

import pytest

from rechunk.io import ROOT, read_json
from rechunk.pusht import add_parser
from rechunk.pusht.manifest import commit, validate_split, verified, version_info
from rechunk.pusht.staging import extract, split, validate_config


def test_cli_has_no_implicit_fetch():
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers(required=True))
    with pytest.raises(SystemExit):
        parser.parse_args(["data", "prepare"])
    args = parser.parse_args(["data", "prepare", "--source", "folder with spaces/archive.zip"])
    assert not args.download and args.source.name == "archive.zip"
    assert parser.parse_args(["data", "select", "--count", "5"]).condition == "public"
    validate_config(read_json(ROOT / "configs" / "data.json"))


def test_whole_episode_permutation():
    train, val = split(9, 6, 0)
    assert (train, val) == split(9, 6, 0)
    assert (len(train), len(val)) == (6, 3)
    assert set(train).isdisjoint(val)
    with pytest.raises(ValueError):
        validate_split([0, 1, 2], [1, 3], 5)
    with pytest.raises(ValueError):
        validate_split([0, 1, 2], [4], 5)


def test_selective_extraction_and_traversal(tmp_path):
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("a.zarr/data/img/0", b"skipped")
        out.writestr("a.zarr/data/state/0", b"fixture")
        out.writestr("b.zarr/data/state/0", b"other")
    extract(archive, tmp_path / "extracted", "a.zarr")
    assert (tmp_path / "extracted/data/state/0").read_bytes() == b"fixture"
    assert not (tmp_path / "extracted/data/img").exists()
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("a.zarr/data/state/../../../escape", b"bad")
    with pytest.raises(ValueError, match="Unsafe"):
        extract(archive, tmp_path / "extracted", "a.zarr")


def test_manifest_checksum_and_immutable_completion(tmp_path):
    identity = {"version": version_info(), "fixture": [3, 5]}
    record = commit(tmp_path, identity, {})
    assert verified(tmp_path) == record
    with pytest.raises(FileExistsError):
        commit(tmp_path, identity, {})
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        verified(tmp_path)


def test_paired_dummy_accounting():
    from rechunk.study.diagnostics import _overall, _paired_summary, _physical

    tags = dict(seed=1, ref=3, phase="example", condition="dummy", horizon=4)
    trial = dict(**tags, predicted=None, corrected_end=None, base_end=None)
    rows = []
    for p, lift, direct in [("A", 3, 1), ("B", 0, 4), ("C", None, 2)]:
        for method, benefit in [("lift", lift), ("direct", direct)]:
            rows.append(
                dict(
                    trial,
                    proposal=p,
                    method=method,
                    accepted=benefit != 0,
                    measured=benefit is not None,
                    delta=benefit,
                )
            )
    method = _overall(list(_physical(rows)))[0]
    assert method["helped_all"] == 1 / 3 and method["unmeasured_accepted"] == 1
    assert method["mean_delta"] == 1.5
    manifest = dict(profile="pilot", cfg={"seeds": [1]}, refs=[3])
    pooled, common = _overall(list(_paired_summary(manifest, rows)))
    assert pooled["available"] == 2 and pooled["contrast_mean"] == -1
    assert common["available"] == 1 and common["contrast_mean"] == 2
    assert common["resamples"] == 0 and common["lower_95"] is None
