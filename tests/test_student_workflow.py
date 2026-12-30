"""Plan, receipt and pairing tests with fictitious outcomes. No model or dynamics calls."""

import csv
import json
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.pendulum_students import analysis as a
from experiments.pendulum_students import design, evaluation, labels, runner, training
from experiments.pendulum_students.__main__ import main, parse
from rechunk.io import digest, read_json, sha256, write_csv, write_json


def test_preview_is_inert_and_partitions_profiles(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Planning must not touch the workload")

    for obj, attr in [
        (labels, "snapshot"),
        (runner, "run"),
        (evaluation, "create_bank"),
        (training, "train"),
    ]:
        monkeypatch.setattr(obj, attr, forbidden)
    main(
        [
            "diagnose",
            "report",
            "--source",
            str(tmp_path / "absent"),
            "--out",
            str(tmp_path / "never"),
            "--wandb",
            "online",
            "--plan",
        ]
    )
    assert not list(tmp_path.iterdir())
    single = design.preview(parse(["single", "--profile", "full", "--plan"]))
    assert single["pretraining"] == 5 and single["post_training"] == 65
    both = design.preview(parse(["single", "chunk", "--profile", "full", "--plan"]))
    assert both["updates"] == 60000 and both["evaluations"] == 140
    assert both["evaluate_cases"] == 154000
    hist = design.preview(parse(["diagnose", "--plan", "--baseline-only"]))
    assert hist["updates"] == 0 and hist["evaluations"] == 1
    assert {
        hist["settings"]["split"],
        both["settings"]["split"],
        design.settings("pilot", False)["split"],
    } == {"diagnostic", "test", "pilot"}


@pytest.mark.parametrize(
    "argv",
    [
        ["diagnose", "single"],
        ["report", "single"],
        ["inspect", "chunk"],
        ["chunk", "chunk"],
        ["single", "--prefixes", "1"],
        ["chunk", "--workers", "0"],
        ["diagnose", "--blocks", "64"],
        ["single", "--seeds", "3322"],
        ["single", "--blocks", "16", "16"],
        ["diagnose", "--arms", "lift"],
        ["publish"],
        ["diagnose", "--baseline-only", "--seeds", "3321"],
    ],
)
def test_incompatible_requests(argv):
    with pytest.raises(SystemExit):
        parse([*argv, "--out", "example"])


def test_parent_forks_and_replanning_across_horizons():
    _, tasks = design.build(
        parse(
            [
                "single",
                "chunk",
                "--blocks",
                "64",
                "16",
                "--prefixes",
                "4",
                "1",
                "--pools",
                "matched",
                "--arms",
                "lift",
                "constrained",
                "--plan",
            ]
        )
    )
    fits = [t for t in tasks.values() if t["stage"] == "fit"]
    assert Counter(t["H"] for t in fits) == {1: 6, 16: 4, 64: 4}
    for t in fits:
        if t["arm"] != "base":
            assert t["parent"] == f"fit/h{t['H']}-s3321-base"
            assert t["updates"] == 400
        checks = [v for v in tasks.values() if v.get("model") == t["name"]]
        assert {v["K"] for v in checks} == ({1, 4} if t["H"] > 1 else {1})
        assert all(v["depends"] == ["bank", t["name"]] for v in checks)
    _, tasks = design.build(parse(["diagnose", "--profile", "full", "--plan"]))
    assert sum(t["stage"] == "fit" for t in tasks.values()) == 9
    assert sum(t["stage"] == "eval" for t in tasks.values()) == 28


def test_episode_pairing_and_censoring():
    rows = [
        {"role": "clean", "episode": 0, "time": 0, "occupancy": 0.1, "hold": False},
        {"role": "anchor", "episode": 0, "time": 30, "occupancy": 0.9, "hold": True},
        {"role": "perturbed", "episode": 0, "time": 30, "occupancy": 0.3, "hold": False},
        {"role": "anchor", "episode": 0, "time": 90, "occupancy": 0.6, "hold": False},
        {"role": "perturbed", "episode": 0, "time": 90, "occupancy": 0.4, "hold": True},
    ]
    [stats] = a.episode_means(rows)
    assert stats["change_occupancy"] == pytest.approx(-0.4)
    assert stats["change_hold"] == 0
    with pytest.raises(ValueError):
        list(a.episode_means(rows + [rows[1]]))
    with pytest.raises(ValueError):
        list(a.episode_means(rows[1:]))
    for r in rows:
        r.update(
            expert_hold=True,
            expert_occupancy=1,
            clipped=0,
            saturation=0,
            peak_speed=1,
            queries=3,
            first_upright_s=None,
            capture_s=None,
            duration_s=10,
        )
    rows[0]["first_upright_s"] = 2
    s = a.describe(rows)
    assert s["capture_conditional_s"] is None
    assert s["first_upright_conditional_s"] == 2
    assert s["first_upright_penalized_s"] == pytest.approx(8.4)
    assert s["capture_penalized_s"] == 10


def test_paired_statistics_resample_clusters_and_flag_partial_seeds():
    assert a.paired_stats(np.array([[0.2, 0.3]]))["hi_pp"] is None
    d = a.paired_stats(np.full((3, 4), 0.25))
    assert d["delta_pp"] == d["lo_pp"] == d["hi_pp"] == 25
    assert d == a.paired_stats(np.full((3, 4), 0.25))
    with pytest.raises(ValueError):
        a.paired_stats(np.array([[np.nan]]))
    obs = []
    for arm, delta in [("continued", 0.0), ("constrained", 0.15)]:
        for i in [1, 2, 3]:
            if i == 3 and arm == "constrained":
                continue
            for j in [3, 4]:
                t = {
                    "arm": arm,
                    "pool": "matched" if delta else "control",
                    "B": 64 if delta else 0,
                    "H": 1,
                    "K": 1,
                    "updates": 400,
                    "count": 8,
                    "seed": i,
                    "episode": j,
                    "fallback": False,
                }
                for k in ("clean", "perturbed", "change"):
                    t[k + "_hold"] = 0
                    t[k + "_occupancy"] = j / 10 + delta
                obs.append(dict(t, policy=a.name(t)))
    c = list(a.comparisons(obs))
    assert len(c) == 6
    assert c[0]["delta_pp"] == pytest.approx(15)
    assert c[0]["left_unmatched"] == 2 and c[0]["seeds"] == [1, 2]
    with pytest.raises(ValueError):
        list(a.comparisons(obs + obs[:1]))


class Immediate:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def map(self, fn, jobs):
        return map(fn, jobs)


@pytest.fixture
def invented(monkeypatch, tmp_path):
    """Replace all scientific functions, input readers and worker creation."""
    counter = Counter()

    def data(source, dest, parent, blocks):
        write_json(dest / "source.json", parent)
        for f in ("model.pt", "d3.npz"):
            (dest / f).write_text("placeholder")
        if blocks:
            write_json(
                dest / "pools.json",
                [
                    {
                        "B": b,
                        "pool": pool,
                        "arm": arm,
                        "ids_sha256": "same",
                        "starts": 2,
                        "single_rows": 2 * b,
                        "chunk_rows": 2,
                    }
                    for b in blocks
                    for pool in design.POOLS
                    for arm in design.ARMS
                ],
            )

    def bank(inputs, dest, split, seed, episodes):
        cases = []
        for i, role in enumerate(
            ["clean", "anchor", "perturbed"] + (["probe"] if split == "diagnostic" else [])
        ):
            cases.append(
                {
                    "case": i,
                    "episode": 0,
                    "role": role,
                    "time": 0,
                    "radius": 1,
                    "phase": "swing",
                    "steps": 100,
                    "expert_occupancy": 0.9,
                    "expert_hold": True,
                }
            )
        d = {"cases": cases}
        write_json(dest / "bank.json", dict(d, bank_id=digest(d)))

    def fit(inputs, dest, *, parent, added, log, **kw):
        counter["fit"] += 1
        (dest / "model.pt").write_text("fake " + dest.name)
        n = kw["updates"] * kw["batch"]
        stats = {"examples": n, "added_examples": n // 2 if added else 0, "updates": kw["updates"]}
        log(stats["updates"], stats)
        write_csv(dest / "learning.csv", [stats])
        write_json(
            dest / "fit.json",
            dict(
                **kw,
                parent_sha256=sha256(parent / "model.pt") if parent else None,
                selection="last",
                data_sha256=sha256(inputs / "d3.npz"),
                train_ids=[2, 4],
                fallback=False,
                post=bool(parent),
                n_added=0 if not added else added[0],
                draw_hashes=["same", "same"],
                final=stats,
            ),
        )
        for n in kw["snapshots"]:
            folder = dest / f"step-{n}"
            folder.mkdir()
            (folder / "model.pt").write_text("fake")

    def load(path, *args):
        assert (path / "model.pt").is_file()
        return SimpleNamespace()

    def evaluate(folder, dest, policy, H, K):
        counter["eval"] += 1
        d = read_json(folder / "bank.json")
        write_json(
            dest / "evaluation.json",
            {"bank_id": d["bank_id"], "H": H, "K": K, "n": len(d["cases"])},
        )
        write_json(
            dest / "outcomes.json",
            [
                dict(
                    c,
                    occupancy=0.35,
                    hold=False,
                    queries=100 // K,
                    H=H,
                    K=K,
                    upright_steps=35,
                    clipped=0,
                    saturation=0.5,
                    peak_speed=3,
                    duration_s=2,
                    first_upright_s=0.1,
                    first_censored=False,
                    capture_s=None,
                    capture_censored=True,
                )
                for c in d["cases"]
            ],
        )

    def stats(inputs, bank, out, policy, count):
        write_json(
            out / "diagnostics.json",
            {
                "clean_expert_rmse": 0.1,
                "clean_rmse": 0.2,
                "clean_near_rmse": None,
                "clean_outside_fraction": 0.1,
                "upright_bias": 0.03,
            },
        )
        write_csv(out / "errors.csv", [{"region": "near", "n": 1}])

    monkeypatch.setattr(labels, "snapshot", lambda *args, **kw: {"fake": True, "seed": 3321})
    monkeypatch.setattr(labels, "import_bank", data)
    monkeypatch.setattr(labels, "examples", lambda p, B, H, pool, arm: (2 if H > 1 else 2 * B,))
    monkeypatch.setattr(evaluation, "create_bank", bank)
    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    monkeypatch.setattr(evaluation, "diagnostics", stats)
    monkeypatch.setattr(training, "train", fit)
    monkeypatch.setattr(training, "load", load)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", Immediate)
    root = tmp_path / "students"
    args = ["--out", str(root), "--source", str(tmp_path / "input"), "--resume"]
    return root, args, counter


def test_synthetic_end_to_end_and_resume(invented):
    p, opts, counter = invented
    main(["single", "report", *opts, "--arms", "constrained", "--no-figures"])
    original = (p / "LATEST").read_text().strip()
    assert counter == Counter(fit=4, eval=4)
    main(["single", "report", *opts, "--arms", "constrained", "--no-figures"])
    assert counter == Counter(fit=4, eval=4)
    main(
        ["chunk", "report", *opts, "--prefixes", "1", "4", "--arms", "constrained", "--no-figures"]
    )
    assert counter == Counter(fit=8, eval=12)
    latest = (p / "LATEST").read_text().strip()
    assert original != latest and (p / original / "report.md").exists()
    assert "Gains over continued BC" in (p / latest / "report.md").read_text()
    with (p / latest / "paired.csv").open() as f:
        contrasts = list(csv.DictReader(f))
    assert {c["contrast"] for c in contrasts} == {
        "base",
        "continued",
        "single_action",
        "same_fit_K1",
    }
    assert all(float(c["delta_pp"]) == 0 for c in contrasts)
    main(["inspect", "--out", str(p)])
    with pytest.raises(ValueError, match="already exists"):
        main(["diagnose", *opts])
    with pytest.raises(ValueError, match="already exists"):
        main(["single", *opts, "--profile", "full"])
    (p / "fit/h1-s3321-base/model.pt").write_text("changed")
    with pytest.raises(ValueError, match="Corrupt"):
        main(["single", *opts])


def test_historical_only_then_diagnostic(invented):
    p, opts, counter = invented
    main(["diagnose", "report", *opts, "--baseline-only", "--no-figures"])
    assert counter == Counter(eval=1)
    main(["diagnose", "report", *opts, "--no-figures"])
    assert counter == Counter(eval=10, fit=3)
    latest = p / (p / "LATEST").read_text().strip()
    assert "Historical" in (latest / "report.md").read_text()
    for paragraph in (latest / "report.md").read_text().split("\n\n"):
        if paragraph.startswith("|"):
            assert len({line.count("|") for line in paragraph.splitlines()}) == 1
    with (latest / "diagnostics.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 10
    main(["report", "--out", str(p), "--no-figures", "--resume"])
    assert counter == Counter(eval=10, fit=3)
    with pytest.raises(ValueError):
        main(["inspect", "--out", str(p), "--task", "../unrelated"])


def test_interrupted_worker_and_missing_tasks(invented, monkeypatch):
    root, opts, counter = invented
    original = evaluation.evaluate

    def interrupt(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(evaluation, "evaluate", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        main(["single", *opts])
    _, ignored, inv = runner.catalog(root, read_json(root / "manifest.json"))
    assert any(v == "failed" for v in ignored.values())
    assert len([r for r in inv if r["status"] != "verified"]) >= 14
    monkeypatch.setattr(evaluation, "evaluate", original)
    main(["single", *opts])
    assert counter["fit"] == 14
    assert not list(root.rglob("FAILED.json"))


def test_status_is_usable_after_damage(invented, capsys):
    root, opts, _ = invented
    main(["diagnose", "report", *opts, "--baseline-only", "--no-figures"])
    capsys.readouterr()
    report = root / (root / "LATEST").read_text().strip()
    (report / "report.md").write_text("corrupted")
    main(["inspect", "--out", str(root)])
    status = json.loads(capsys.readouterr().out)
    assert "Corrupt" in status["latest_error"] and not status["latest_covers_verified"]
    assert status["pending"] == []
    request = next((root / "requests").glob("*/tasks.json"))
    request.write_text("changed")
    main(["inspect", "--out", str(root)])
    status = json.loads(capsys.readouterr().out)
    assert "no verified request" in status["ignored"]["eval/historical-k1"]
    with pytest.raises(ValueError, match="No verified evaluation"):
        main(["report", *opts, "--no-figures"])


def test_failed_report_retry_and_offline_mirror(invented, monkeypatch):
    from experiments.pendulum_students import reporting

    root, opts, counter = invented
    original = reporting.report

    def stop(root, meta, valid, inventory, ignored, dest, logger, task):
        logger.metrics("discard", {"item": 1})
        with (dest / "metrics.jsonl").open("a") as f:
            f.write('{"torn"')
        raise RuntimeError("interrupted report")

    monkeypatch.setattr(reporting, "report", stop)
    with pytest.raises(RuntimeError, match="interrupted report"):
        main(["single", "report", *opts, "--arms", "constrained", "--no-figures"])
    assert not (root / "LATEST").exists()
    monkeypatch.setattr(reporting, "report", original)
    main(["report", *opts, "--no-figures"])
    report = root / (root / "LATEST").read_text().strip()
    local = [json.loads(row) for row in (report / "metrics.jsonl").read_text().splitlines()]
    assert local and not any("discard/item" in row for row in local)
    sent = []

    @contextmanager
    def fake_session(mode, meta, task, dest, *, replay=False):
        assert mode == "offline" and replay is True
        tracker = SimpleNamespace(send=lambda callback, item: sent.append(item))
        yield SimpleNamespace(tracker=tracker)

    monkeypatch.setattr(runner, "session", fake_session)
    monkeypatch.setattr(runner.tracking, "preflight", lambda mode: None)
    main(["publish", *opts, "--wandb", "offline"])
    assert local == sent
    sent.clear()
    main(["publish", *opts, "--wandb", "offline", "--task", "fit/h1-s3321-base"])
    assert sent[0] == "train" and sent[1]["train/update"] == 800
    assert sent[2]["fit/final_updates"] == 800
    assert counter == Counter(fit=4, eval=4)


def test_post_training_audit_rejects_misaligned_exposure():
    from experiments.pendulum_students.reporting import _check_fit

    cfg, tasks = design.build(parse(["single", "--plan"]))
    task = tasks["fit/h1-s3321-b64-matched-constrained"]
    parent = task["parent"]
    valid = {
        parent: ({}, {"files": {"model.pt": "weights"}}),
        "data": ({}, {"files": {"d3.npz": "archive"}}),
    }
    settings = {k: cfg[k] for k in ("batch", "lr", "width")}
    budget = task["updates"] * cfg["batch"]
    fit = dict(
        task,
        **settings,
        parent_sha256="weights",
        data_sha256="archive",
        selection="last",
        final={"updates": task["updates"], "examples": budget, "added_examples": budget // 2},
        post=True,
        fallback=False,
        n_added=128,
        draw_hashes=["clean", "paired"],
    )
    pools = {(64, "matched", "constrained"): {"single_rows": 128, "ids_sha256": "starts"}}
    seen = {}

    def check(**changes):
        _check_fit(task, dict(fit, **changes), {"cfg": cfg}, valid, pools, seen)

    check()
    for change in (
        {"parent_sha256": "changed"},
        {"draw_hashes": ["changed", "paired"]},
        {"draw_hashes": ["clean", "changed"]},
        {"n_added": 127},
        {"fallback": True},
        {"final": dict(fit["final"], added_examples=budget)},
    ):
        with pytest.raises(ValueError):
            check(**change)
