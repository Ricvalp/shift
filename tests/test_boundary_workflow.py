"""Local software checks on synthetic records only. No scientific workload."""

import csv
import json

import numpy as np
import pytest

from experiments.boundary import __main__ as command
from experiments.boundary import analysis, design, evaluate, history, reporting, runner, store
from rechunk.artifacts import transaction
from rechunk.io import ROOT, code_id, digest, read_json, sha256, write_csv, write_json
from rechunk.recovery import cli, pendulum


def test_preview_is_inert(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "run", lambda *a: pytest.fail("entered runner"))
    monkeypatch.setattr(pendulum, "data", lambda *a: pytest.fail("generated data"))
    monkeypatch.setenv("RECHUNK_WANDB", "online")
    args = [
        "limits",
        "mismatch",
        "scaling",
        "--plan",
        "--profile",
        "full",
        "--out",
        str(tmp_path / "out"),
    ]
    command.main(args)
    plan = json.loads(capsys.readouterr().out)
    assert list(tmp_path.iterdir()) == []
    assert plan["estimates"]["limits"][0]["pairs"] == 2800
    assert len(plan["estimates"]["limits"]) == 7
    assert {r["starts"] for r in plan["estimates"]["mismatch"]} == {32}
    assert command.parse(args).wandb == "disabled"
    assert pendulum.ACTION_LIMIT == 3 and cli.PENDULUM["horizons"] == [1, 2, 4, 8, 16, 32, 64]
    assert cli.PILOT["pendulum"]["anchors"] == 3


def test_immutable_identity_and_resume(tmp_path):
    meta = dict(resource="mock", seed=20)
    task = dict(name="mock/a", stage="mock", C=4)
    path = tmp_path / task["name"]
    store.init(tmp_path, meta, True)
    with pytest.raises(RuntimeError):
        store.stage(tmp_path, meta, task, {}, True, lambda p: (_ for _ in ()).throw(RuntimeError()))
    assert store.scan(tmp_path, meta, ["mock"])[1] == {"mock/a": "failed"}
    rec, ran = store.stage(
        tmp_path, meta, task, {}, True, lambda p: write_json(p / "data.json", {"a": 1})
    )
    assert ran
    assert not store.stage(tmp_path, meta, task, {}, True, lambda p: pytest.fail())[1]
    assert store.identify(meta, task, {}) != store.identify(meta, dict(task, C=3), {})
    child = dict(name="other/test", stage="other")
    store.stage(tmp_path, meta, child, {"mock/a": rec["checksum"]}, True, lambda p: None)
    assert store.ready(tmp_path, meta, child["name"])[0] == child
    with pytest.raises(ValueError):
        store.stage(tmp_path, meta, dict(task, C=3), {}, True, lambda p: None)
    write_json(path / "data.json", {"a": 2})
    assert store.scan(tmp_path, meta, ["other"])[1]
    with pytest.raises(ValueError):
        store.init(tmp_path, dict(meta, seed=10), True)


def test_cohort_and_shard_keys(tmp_path):
    bank = dict(
        starts=[
            dict(start=j, anchor=j // 8, radius=[0.5, 1, 2, 4][j // 2 % 4], direction=j % 2)
            for j in range(400)
        ]
    )
    for s in bank["starts"]:
        s.update(time=s["anchor"], episode=0)
    # Construct one saturated window at the end of the synthetic archive.
    u = np.zeros((1, 120, 1))
    u[0, 112, 0] = 3
    bank["focus"] = design.select_focus(dict(u=u), bank)
    args = command.parse(["methods", "--out", str(tmp_path)])
    meta = design.manifest(args)
    assert [s["start"] for s in design.cohort(meta, bank)] == [0, 6, 392, 398]
    assert all(t["horizons"][-1] == 64 for t in runner.jobs(meta, "methods", bank, args))
    meta.update(profile="full", horizons=design.HORIZONS)
    jobs = list(runner.jobs(meta, "limits", bank, args))
    shards = []
    for i in range(3):
        args.shard = i, 3
        shards.extend(runner.jobs(meta, "limits", bank, args))
    assert len(jobs) == len(shards) == 350 and {digest(t) for t in jobs} == {
        digest(t) for t in shards
    }


def test_moving_target_chart_and_replay_identity():
    x, y, a, b, rec = np.array([[7.0, 6.0], [0.2, 2.0], [3.0, 5.0], [4.0, 6.0], [3.0, 4.0]])
    replay = evaluate.decompose(x, y, a, b, rec, b)
    np.testing.assert_allclose(
        replay["physical_residual"],
        replay["model_residual"]
        + replay["D_err"]
        - replay["D_err_expert"]
        + replay["recorded_offset"],
    )
    recorded = evaluate.decompose(x, y, a, b, rec, rec)
    np.testing.assert_allclose(
        recorded["physical_residual"], recorded["model_residual"] + recorded["D_err"]
    )
    assert recorded["winding_change"] == 1


def test_independent_execution_caps(monkeypatch):
    def branches(dyn, bc, q, prefixes, steps):
        assert dyn.limit == 4 and prefixes[1][0, 0] == 3.75
        assert np.all(bc(np.ones((2, 2))) == 3)
        return np.array([3, 5]), np.array([False, True])

    monkeypatch.setattr(evaluate.swing, "branches", branches)
    rows = [
        dict(
            start=1,
            kind="proposal",
            time=0,
            peak=3.75,
            actions=[[3.75]],
            query=[1.0, 0.0],
            horizon=1,
            method="lift",
            restart=0,
        )
    ]
    raw = lambda x: np.full((2, 1), 9.0)
    out = list(evaluate.utility(rows, dict(P=3, cfg=dict(frames=120)), design.Cell(3, 4, 3), raw))
    assert out[0]["delta"] == 2
    assert np.all(evaluate.policy(raw, 2.5, 3)(None) == 2.5)
    assert np.all(evaluate.policy(raw, 4, 5)(None) == 4)


def test_first_restart_and_deploy_horizon_are_blind_to_truth():
    r = dict(
        cell="mock",
        method="shooting",
        start=1,
        episode_id=2,
        anchor=0,
        radius=1,
        eligible=True,
        model_valid=True,
        valid=False,
        recovered=False,
        useful=False,
        any_restart=True,
        delta=-3,
        horizon=2,
        **{k: "excluded" for ev in analysis.EVENTS for k in (ev, "combined_" + ev)},
    )
    later = dict(r, restart=1, valid=True, recovered=True, delta=4)
    assert not evaluate.choose([later, dict(r, restart=0)])["valid"]
    with pytest.raises(ValueError):
        evaluate.choose([later])
    out = analysis.collapse([dict(later, horizon=4, full="unresolved"), r])
    assert out["full"] == "unresolved"
    assert out["recovered"] and out["deployed"] == 2 and not out["deploy_valid"]
    assert out["deploy_gain"] == -3 and out["verified_gain"] == 0


def _historical(root, ext):
    cfg = dict(horizons=[1, 4])
    meta = dict(
        experiment="pendulum",
        profile="full",
        cfg=cfg,
        seed=53,
        device="cpu",
        code=code_id(),
        dependencies={},
        cells=dict(exact=dict(kind="exact")),
    )
    write_json(root / "manifest.json", meta)
    meta["group"] = "pendulum-full-" + digest(meta)[:10]
    bank = dict(
        starts=[
            dict(start=i, time=2, episode_id=i, query=[1, 0], radius=0.5, direction=0, redraws=0)
            for i in range(2)
        ]
    )

    def data(i, flip):
        return [
            dict(
                method="lift",
                start=i,
                horizon=h,
                reason="ok",
                valid=True,
                model_valid=(h == 4 and i == int(flip)),
            )
            for h in cfg["horizons"]
        ]

    parents = {}
    for name in ("base", "exact", "extension"):
        path = root / name
        info = dict(meta, cell=name)
        if name == "extension":
            path = ext
            info = dict(
                info,
                cfg=dict(
                    cfg,
                    torque_limit=4,
                    source_group=meta["group"],
                    extension_sha256=sha256(ROOT / "experiments/pendulum_torque.py"),
                ),
            )
        with transaction(path, digest([info, parents]), info, parents, False):
            if name == "base":
                np.savez(path / "data.npz", u=np.zeros((1, 2)))
                (path / "model.pt").write_bytes(b"mock")
            else:
                journal = []
                for i in range(2):
                    rows = data(i, name == "extension")
                    if name == "exact":
                        for r in rows:
                            r.update(first=r["model_valid"], restart=0)
                    journal.append(dict(id=str(i), value=rows, hash=digest(rows)))
                (path / "candidates.jsonl").write_text(
                    "".join(json.dumps(j) + "\n" for j in journal)
                )
                if name == "exact":
                    write_json(path / "bank.json", bank)
                    write_csv(path / "attempts.csv", [r for j in journal for r in j["value"]])
        parents[name] = read_json(path / "DONE.json")["checksum"]


def test_verified_extension_without_restart_and_balanced_gains(tmp_path):
    left, right = tmp_path / "a", tmp_path / "b"
    _historical(left, right)
    result = history.audit(left, right)
    assert not result["ignored"], result
    assert result["paired"]["gained_ids"] == [1] and result["paired"]["lost_ids"] == [0]
    assert result["paired"]["array_equality"] == {"u": True}
    (right / "candidates.jsonl").write_text("changed")
    assert "comparison" in history.audit(left, right)["ignored"]


def test_saved_result_join_and_contradiction(tmp_path):
    # Invented records only, no scientific functions or figures.
    args = command.parse(
        ["report", "--out", str(tmp_path), "--reconstruct", "--no-figures", "--resume"]
    )
    meta = design.manifest(args)
    bank = dict(
        focus=[0],
        bank_id="mock",
        tau=1.0,
        epsilon=0.1,
        starts=[dict(start=0, anchor=0, direction=0, radius=0.5)],
    )
    store.init(tmp_path, meta, True)
    store.stage(
        tmp_path,
        meta,
        dict(name="prepare", stage="prepare"),
        {},
        True,
        lambda p: write_json(p / "bank.json", bank),
    )
    s = dict(
        start=0, anchor=0, episode_id=3, horizon=8, time=4, radius=0.5, eligible=True, phase="swing"
    )
    common = dict(methods=["lift"], starts=[0], horizons=[8])
    r = dict(
        **s,
        kind="proposal",
        method="lift",
        restart=0,
        solver_ok=True,
        solver_reason="ok",
        reason="ok",
        diagnostics={},
        query=[0, 0],
        peak=2.0,
        model_valid=True,
        first=True,
        valid=True,
        actions=[[2.0]],
    )
    win = dict(
        kind="window",
        anchor=0,
        horizon=8,
        saturated=1,
        reference=None,
        diagnostics=dict(active=[0], inward=True),
    )
    for name in ("d3c3s3", "d3c4s3"):
        task = dict(name="limits/" + name, stage="limits", spec=design.cell(name).spec(), **common)
        store.stage(tmp_path, meta, task, {}, True, lambda p: store.save_rows(p, [win, r]))
    runner.report(tmp_path, meta, args)
    path = tmp_path / (tmp_path / "LATEST").read_text().strip()
    with (path / "paired.csv").open() as f:
        assert all(int(x["both"]) == 1 for x in csv.DictReader(f))
    with (path / "coverage.csv").open() as f:
        assert all(x["useful"] == "" for x in csv.DictReader(f))
    evid = ({}, {}, {}, {}, {}, [])
    evid[0]["d3c3s3", 0, 8] = dict(
        query=r["query"], full="excluded", tolerance="unresolved", equality="excluded"
    )
    evid[1]["d3c3s3", 0, 8] = evid[1]["d3c4s3", 0, 8] = dict(saturated=0, active=[])
    valid, _ = store.scan(tmp_path, meta, ["limits"])
    with pytest.raises(ValueError, match="conflicting"):
        reporting.join(tmp_path, meta, valid, bank, tmp_path, evid)
    assert (tmp_path / "contradictions.csv").exists()


def test_saved_diagnostics_reference_and_utility(tmp_path):
    """Mock cross-stage schemas including B=1 unavailability and a shared reference."""
    args = command.parse(
        ["report", "--out", str(tmp_path), "--reconstruct", "--no-figures", "--resume"]
    )
    meta = design.manifest(args)
    store.init(tmp_path, meta, True)
    bank = dict(
        focus=[0],
        bank_id="mock",
        tau=1.0,
        epsilon=0.1,
        starts=[dict(start=0, anchor=0, direction=0, radius=0.5)],
    )
    store.stage(
        tmp_path,
        meta,
        dict(name="prepare", stage="prepare"),
        {},
        True,
        lambda p: write_json(p / "bank.json", bank),
    )
    s = dict(
        start=0,
        anchor=0,
        episode_id=3,
        time=4,
        radius=0.5,
        direction=0,
        redraws=0,
        eligible=True,
        phase="swing",
    )
    common = dict(
        methods=["shared"], starts=[0], horizons=[1, 8], spec=design.cell("d3c3s3").spec()
    )

    def shard(stage, records):
        path = stage + "/mock"
        task = dict(name=path, stage=stage.split("/")[0], **common)
        store.stage(tmp_path, meta, task, {}, True, lambda p: store.save_rows(p, records))

    def window(h):
        ref = dict(
            ok=h != 1,
            seconds=0.1,
            total_seconds=0.15,
            proposals=[],
            reason="ok" if h != 1 else "incompatible",
        )
        return dict(
            kind="window",
            anchor=0,
            horizon=h,
            saturated=1,
            reference=ref,
            labels=1,
            diagnostics=dict(active=[0], inward=h != 1, rho_lin=0.6, signs=[-1], slack=[0]),
        )

    def proposal(h):
        r = dict(
            **s,
            kind="proposal",
            method="shared",
            restart=0,
            solver_ok=h != 1,
            horizon=h,
            solver_reason="ok" if h != 1 else "reference_unavailable",
            reason="ok" if h != 1 else "reference_unavailable",
            diagnostics={},
            query=[0, 0],
            target=[1, 2],
            recorded=[1, 2],
            model_valid=h != 1,
            first=h != 1,
            valid=h != 1,
        )
        if h != 1:
            r.update(peak=3.0, actions=[[3.0]], fixed_error=1e-12, end_error=0.002)
        return r

    shard("methods", [window(1), proposal(1), window(8), proposal(8)])
    shard(
        "directions",
        [
            dict(window(8), reference=None),
            dict(s, kind="direction", horizon=8, feasible=True, blocked=True),
        ],
    )
    shard(
        "utility/methods",
        [
            dict(
                kind="utility",
                method="shared",
                horizon=8,
                start=0,
                restart=0,
                delta=8,
                occupancy=0.5,
                hold=True,
            )
        ],
    )
    oracle = dict(
        **s,
        kind="oracle",
        query=[0, 0],
        target=[1, 2],
        horizon=8,
        result=dict(
            full="witness",
            equality="witness",
            tolerance="witness",
            witnesses={"full": dict(peak=2.0)},
            work={},
            branches=[dict(winding=0)],
            borderline=False,
            budget_limited=False,
            seconds=0.1,
        ),
    )
    shard("oracle", [oracle])
    shard(
        "margin",
        [
            dict(
                s,
                kind="margin",
                query=[0, 0],
                target=[1, 2],
                horizon=8,
                result=dict(lower=1.0, upper=2.0, trials=[dict(cap=1.0, status="excluded")]),
            )
        ],
    )
    runner.report(tmp_path, meta, args)
    path = tmp_path / (tmp_path / "LATEST").read_text().strip()
    with (path / "coverage.csv").open() as f:
        out = {r["unit"]: r for r in csv.DictReader(f)}
    assert out["any"]["useful"] == "1" and out["1"]["unavailable"] == "1"
    with (path / "reference-cost.csv").open() as f:
        cost = {r["horizon"]: r for r in csv.DictReader(f)}
    assert cost["1"]["total_seconds_per_label"] == "" and cost["8"]["assigned_labels"] == "1"


def test_saved_publication_requires_explicit_mode_and_verified_receipt(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from rechunk import tracking

    with pytest.raises(SystemExit):
        command.parse(["publish", "--out", str(tmp_path)])
    args = command.parse(["publish", "--out", str(tmp_path), "--wandb", "offline"])
    meta = design.manifest(args)
    store.init(tmp_path, meta, True)
    name = "reports/mock"
    task = dict(name=name, stage="report")
    store.stage(
        tmp_path, meta, task, {}, False, lambda p: write_json(p / "metrics.jsonl", {"mock": 1})
    )
    (tmp_path / "LATEST").write_text(name)
    sent = []

    @contextmanager
    def mock_session(*args, replay):
        assert replay
        yield SimpleNamespace(tracker=SimpleNamespace(send=lambda fn, obj: sent.append(obj)))

    monkeypatch.setattr(tracking, "preflight", lambda m: None)
    monkeypatch.setattr(runner, "session", mock_session)
    runner.publish(args)
    assert sent == [dict(mock=1)]
    (tmp_path / name / "metrics.jsonl").write_text("changed")
    with pytest.raises(ValueError):
        runner.publish(args)
