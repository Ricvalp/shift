"""Synthetic receipt and CSV fixtures for the 1B paired seed summary."""

import csv

import pytest

from experiments.pushing_seeds import summarize
from rechunk.artifacts import transaction
from rechunk.io import digest, read_json, write_csv, write_json


def _run(root, seed, *, reuse=False, overlap=True, bad_delta=False, **settings):
    meta = dict(
        experiment="pushing",
        profile="full",
        cells={"exact": {"kind": "exact"}},
        seed=seed,
        code="fake",
        dependencies={"demo": 1},
        cfg=dict(kinds=[], data_seed=42, restarts=3, lm_steps=10),
    )
    meta.update(settings)
    if reuse:
        meta["reuse"] = {"manifest": "fake"}
    root.mkdir()
    write_json(root / "manifest.json", meta)
    group = f"pushing-full-{digest(meta)[:10]}"
    info = dict(meta, group=group, cell="base")
    with transaction(root / "base", digest([info, {}]), info, {}, False):
        pass
    parents = {"base": read_json(root / "base" / "DONE.json")["checksum"]}
    info = dict(meta, group=group, cell="exact")
    rates = {
        "Continued BC": 0.1,
        "ReCHUNK": 0.6,
        "Direct": 0.5,
        "Paired lift": 0.7,
        "Paired direct": 0.4,
        "Shooting": 0.2 if seed == 1 else 0.4,
        "Matched PATCH": 0.4,
        "Matched shooting": 0.5,
    }
    policies, comparisons = [], []
    for policy, rate in rates.items():
        fallback = policy.startswith("Matched") and not overlap
        n = 0 if fallback or policy == "Continued BC" else 3
        row = dict(policy=policy, fallback=fallback, distinct_labels=n)
        for split in ("controlled", "natural", "nominal"):
            row[split + "_trials"] = 10
            row[split + "_success"] = rate
            row[split + "_final_success"] = 0.1
        policies.append(row)
    for split in ("controlled", "natural", "nominal"):
        for pool in ("all", "matched"):
            ok = pool == "all" or overlap
            delta = 0.6 - rates["Shooting"] if pool == "all" else -0.1
            comparisons.append(
                dict(
                    pool=pool,
                    type=split,
                    trials=10,
                    available=ok,
                    delta_success=delta if ok else None,
                    delta_final_success=int(bad_delta) if ok else None,
                )
            )
    with transaction(root / "exact", digest([info, parents]), info, parents, False):
        write_csv(root / "exact" / "policy.csv", policies)
        write_csv(root / "exact" / "policy-comparison.csv", comparisons)
    return root


def _read(out, name="summary"):
    with (out / f"{name}.csv").open() as f:
        return [
            r for r in csv.DictReader(f) if r["type"] == "controlled" and r["metric"] == "success"
        ]


def test_paired_seed_means_and_missing_cohort(tmp_path):
    a = _run(tmp_path / "a", 1, reuse=True)
    b = _run(tmp_path / "b", 2, overlap=False)
    out = tmp_path / "out"
    summarize([b, a], out)
    scores = {(r["comparator"], r["pool"]): r for r in _read(out)}
    row = scores["Shooting", "all"]
    assert row["seeds"] == "[1,2]" and row["n"] == "2"
    assert float(row["mean_delta"]) == pytest.approx(0.3)
    assert float(row["sd_delta"]) == pytest.approx(0.02**0.5)
    row = scores["Shooting", "matched"]
    assert row["n"] == "1" and row["sd_delta"] == "" and row["missing_seeds"] == "[2]"
    assert float(row["mean_delta"]) == pytest.approx(-0.1)
    assert float(scores["Continued BC", "all"]["mean_delta"]) == pytest.approx(0.5)
    assert float(scores["Direct", "all"]["mean_delta"]) == pytest.approx(0.1)
    assert float(scores["Direct", "matched"]["mean_delta"]) == pytest.approx(0.3)
    (missing,) = [r for r in _read(out, "seeds") if r["available"] == "False"]
    assert missing["seed"] == "2" and missing["delta"] == ""
    assert set(read_json(out / "sources.json")["sources"]) == {"1", "2"}
    with pytest.raises(FileExistsError):
        summarize([a], out)


def test_single_fit_and_empty_pool(tmp_path):
    source = _run(tmp_path / "a", 1, overlap=False)
    out = tmp_path / "out"
    summarize([source], out)
    assert all(r["sd_delta"] == "" for r in _read(out))
    (absent,) = [r for r in _read(out) if r["n"] == "0"]
    assert absent["mean_delta"] == "" and absent["missing_seeds"] == "[1]"
    with pytest.raises(ValueError, match="outside"):
        summarize([source], source / "summary")


@pytest.mark.parametrize(
    "changes",
    [
        dict(seed=1),
        dict(seed=2, profile="pilot"),
        dict(seed=2, code="other"),
        dict(seed=2, dependencies={}),
        dict(seed=2, bad_delta=True),
        dict(seed=2, cfg=dict(kinds=[], data_seed=43, restarts=3, lm_steps=10)),
    ],
)
def test_invalid_comparison_leaves_no_output(tmp_path, changes):
    a, b = _run(tmp_path / "a", 1), _run(tmp_path / "b", **changes)
    with pytest.raises(ValueError):
        summarize([a, b], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_corrupt_source_rejected(tmp_path):
    source = _run(tmp_path / "a", 1)
    (source / "exact" / "policy.csv").write_text("edited")
    with pytest.raises(ValueError, match="Corrupt artifact"):
        summarize([source], tmp_path / "out")
