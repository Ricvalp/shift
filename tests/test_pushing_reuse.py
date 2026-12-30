"""Receipt and import tests with byte strings instead of trained models or rollouts."""

import pytest

from rechunk.artifacts import transaction
from rechunk.io import digest, read_json, write_json
from rechunk.recovery.reuse import _ORIGINAL_CODE, import_inputs, inspect_source


@pytest.fixture
def archive(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "comparison"
    cfg = dict(K=4, solver={"endpoint_tol": 1e-6})
    old = dict(
        experiment="pushing",
        profile="pilot",
        seed=7,
        device="cpu",
        dependencies={"python": "fixture"},
        cells={name: {"kind": name} for name in ("exact", "standard", "multistep")},
        code=_ORIGINAL_CODE,
        cfg=cfg,
    )
    meta = dict(old, code="new", cfg=dict(cfg, restarts=3, lm_steps=10))
    group = f"pushing-pilot-{digest(old)[:10]}"
    source.mkdir()
    write_json(source / "manifest.json", old)
    parents = {}
    for cell in ("base", *old["cells"]):
        info = dict(old, group=group, cell=cell)
        path = source / cell
        with transaction(path, digest([info, parents]), info, parents, False):
            if cell == "base":
                files = ["data.npz", "policy.pt", "proposals.json", "handoffs.json", "learning.csv"]
            elif cell == "exact":
                files = []
            else:
                files = ["model.pt", "learning.csv", "validation.json"]
            for name in [*files, "candidates.jsonl", "evaluation.csv"]:
                (path / name).write_bytes(f"fake-{cell}-{name}".encode())
        if cell == "base":
            parents = {"base": read_json(path / "DONE.json")["checksum"]}
    return source, dest, meta


def test_read_only_and_resumable(archive):
    source, dest, meta = archive
    before = {f: f.read_bytes() for f in source.rglob("*") if f.is_file()}
    reuse = inspect_source(source, dest, meta)
    assert not dest.exists()
    assert str(source) not in str(reuse)
    assert reuse["manifest"] == digest(read_json(source / "manifest.json"))
    assert set(reuse["checksums"]) == {"base", "exact", "standard", "multistep"}
    for name in reuse["checksums"]:
        out = dest / name
        out.mkdir(parents=True, exist_ok=True)
        import_inputs(source, reuse, name, out)
        import_inputs(source, reuse, name, out)
        if name == "base":
            expected = {"data.npz", "policy.pt", "proposals.json", "handoffs.json", "learning.csv"}
        elif name == "exact":
            expected = set()
        else:
            expected = {"model.pt", "learning.csv", "validation.json"}
        assert {file.name for file in out.iterdir()} == expected
        for file in out.iterdir():
            src = source / name / file.name
            assert file.read_bytes() == before[src] and not file.samefile(src)
    assert {f: f.read_bytes() for f in source.rglob("*") if f.is_file()} == before


@pytest.mark.parametrize(
    "changes",
    [
        dict(profile="full"),
        dict(seed=8),
        dict(dependencies={}),
        dict(cells={}),
        dict(device="cuda"),
    ],
)
def test_study_must_match(archive, changes):
    source, dest, meta = archive
    with pytest.raises(ValueError, match="matching"):
        inspect_source(source, dest, dict(meta, **changes))


def test_only_shooting_settings_can_differ(archive):
    source, dest, meta = archive
    meta["cfg"]["lm_steps"] += 1
    inspect_source(source, dest, meta)
    meta["cfg"]["solver"]["endpoint_tol"] = 1e-4
    with pytest.raises(ValueError, match="matching"):
        inspect_source(source, dest, meta)
    manifest = source / "manifest.json"
    write_json(manifest, dict(read_json(manifest), code="unrelated"))
    with pytest.raises(ValueError, match="revision"):
        inspect_source(source, dest, meta)


def test_fails_closed_even_for_unused_results(archive):
    source, dest, meta = archive
    (source / "exact" / "evaluation.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Corrupt artifact"):
        inspect_source(source, dest, meta)
    assert not dest.exists()


def test_stale_parent_and_unsigned_input(archive):
    source, dest, meta = archive
    receipt = source / "standard" / "DONE.json"
    done = read_json(receipt)
    write_json(receipt, dict(done, parents={}))
    with pytest.raises(ValueError, match="parent"):
        inspect_source(source, dest, meta)
    del done["files"]["model.pt"]
    write_json(receipt, dict(done, checksum=digest(done["files"])))
    with pytest.raises(ValueError, match="Missing"):
        inspect_source(source, dest, meta)


def test_tampering_after_verification(archive):
    source, dest, meta = archive
    reuse = inspect_source(source, dest, meta)
    (source / "standard" / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        import_inputs(source, reuse, "standard", dest / "standard")
    assert not (dest / "standard" / "model.pt").exists()
    import_inputs(source, reuse, "base", dest / "base")
    (dest / "base" / "data.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt imported"):
        import_inputs(source, reuse, "base", dest / "base")


def test_nested_and_aliased_roots_rejected(archive):
    source, dest, meta = archive
    dest.symlink_to(source, target_is_directory=True)
    for target in (source, source / "nested", source.parent, dest):
        with pytest.raises(ValueError, match="separate"):
            inspect_source(source, target, meta)
