"""Small invented journals and arrays. No teacher, training or evaluation runs."""

import json

import numpy as np
import pytest

from experiments.peano import pushing, pushing_jobs, pushing_retry, state
from experiments.peano import pushing_bounds as bounds
from experiments.peano.pushing_refit_data import freeze
from rechunk.io import digest, encode, read_json, write_json
from rechunk.recovery.cli import PUSHING


def _student(method, radius):
    return pushing._student(
        17, "exact", 16, "standard", method, bounds.PRIMARY[method], 2, pulse_mm=radius
    )


def _save_retry(retry, teacher, spec, cfg, accepted):
    attempts = [
        dict(stage="smooth", reason="bounds"),
        dict(
            stage="bounded",
            reason="integration",
            accepted_steps=128,
            detail=dict(detail="accepted step limit", s=0.4),
        ),
    ]
    diag = dict(
        bounded_attempted=True,
        bounded_failure="integration",
        smooth_reason="bounds",
        attempts=attempts,
    )
    old = dict(accepted, reason="integration", accepted=False, diagnostics=diag)
    del old["actions"]
    case = dict(
        seed=17,
        pulse_mm=cfg["pulse_mm"],
        teacher=teacher,
        id=spec["id"],
        time=12,
        label_hash=digest(old),
    )
    write_json(
        retry / "prepare" / (pushing_retry._case_id(case) + ".json"),
        dict(case=case, spec=spec, cfg=cfg, original=old),
    )
    extended = dict(
        diag,
        bounded_max_steps=512,
        bounded_progress={"128": 0.4},
        bounded_failure=None,
        accepted_steps=210,
        attempts=[attempts[0], dict(stage="bounded", reason="ok", accepted_steps=210)],
    )
    write_json(
        retry / pushing_retry._path(512, case) / "decision.json",
        dict(case=case, cap=512, executed=True, label=dict(accepted, diagnostics=extended)),
    )
    return case, old


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setitem(PUSHING, "train_times", [12])
    monkeypatch.setitem(PUSHING, "draws", 2)
    parent, retry, out = (tmp_path / d for d in ("original", "retry", "prepared"))
    config = dict(
        study="pushing",
        seeds=[17],
        profile="full",
        shards=2,
        kinds=["exact"],
        pulses_mm=list(bounds.PULSES),
    )
    plan = dict(run_id="original", config=config)
    cfg = pushing.settings(config)
    base = parent / pushing.base_id(17)
    base.mkdir(parents=True)
    np.savez(base / "data.npz", x=np.zeros((1, 97, 8)), u=np.zeros((1, 96, 2)), goal=np.zeros(3))
    cases = []
    for r, missing in [(25, []), (50, [1]), (80, [1, 3])]:
        sub = dict(cfg, pulse_mm=r, train_pulse=r / 1000, geometry="standard")
        bank = []
        for i in range(4):
            prefix = np.zeros((4, 2))
            if i % 2:
                prefix[:, 0] = r / 2000
            bank.append(
                dict(
                    id=i,
                    time=12,
                    condition=("natural", "assisted")[i % 2],
                    draw=i // 2,
                    prefix=prefix,
                    requested=prefix,
                )
            )
        write_json(base / bounds.bank_name(r), bank)
        for method in ("constrained", "shooting"):
            task = _student(method, r)
            folder = parent / task["id"]
            write_json(folder / "condition.json", dict(cfg=sub, job=task))
            rows = {}
            for shard in range(2):
                key = task["depends"][shard + 1]
                target = parent / key / "candidates.jsonl"
                target.parent.mkdir(parents=True)
                records = []
                for spec in pushing_jobs._part(bank, 2, shard):
                    i = spec["id"]
                    value = i if method == "constrained" else i + 10
                    label = dict(
                        id=i,
                        time=12,
                        condition=spec["condition"],
                        proposal_digest=digest((r, spec)),
                        geometry="standard",
                        method=method,
                        query=np.full(8, i),
                        anchor=np.zeros(8),
                        actions=np.full((16, 2), value / 100),
                        accepted=True,
                        reason="ok",
                        endpoint_error=0,
                        cost=dict(model_calls=3, derivative_calls=1, solver_seconds=0.1),
                    )
                    if method == "constrained" and i in missing:
                        case, label = _save_retry(retry, key, spec, sub, label)
                        cases.append(case)
                    else:
                        rows[i] = label
                    records.append(
                        encode(dict(hash=digest(label), value=label, id=f"{method}-{i}"))
                    )
                target.write_text("\n".join(records) + "\n")
            ids = sorted(rows)
            write_json(
                folder / "cohort.json",
                dict(policy=task["policy"], ids=ids, pulse_mm=r, fallback=False),
            )
            np.savez(
                folder / "windows.npz",
                ids=ids,
                x=[rows[i]["query"] for i in ids],
                u=[rows[i]["actions"] for i in ids],
            )
    write_json(retry / "prepare/selection.json", dict(source=plan["run_id"], cfg=cfg, cases=cases))
    return parent, retry, plan, cases, out


def test_freeze_inserts_recovered_labels_at_their_original_indices(sources):
    parent, retry, _, _, out = sources
    before = state.files(parent), state.files(retry)
    cells = freeze(*sources)
    assert cells == [
        dict(seed=17, pulse_mm=r, ids=[0, 1, 2, 3], added=added)
        for r, added in [(25, []), (50, [1]), (80, [1, 3])]
    ]
    for cell in cells:
        with np.load(out / "s17" / f"r{cell['pulse_mm']:03d}.npz", allow_pickle=False) as rows:
            np.testing.assert_array_equal(rows["ids"], np.arange(4))
            np.testing.assert_array_equal(rows["x"], np.stack([np.full(8, i) for i in range(4)]))
            np.testing.assert_array_equal(
                rows["u"], np.stack([np.full((16, 2), i / 100) for i in range(4)])
            )
    assert (state.files(parent), state.files(retry)) == before


@pytest.mark.parametrize(
    "field",
    [
        "solver",
        "hash",
        "spec",
        "step",
        "budget",
        "skipped",
        "failed",
        "query",
        "bounds",
        "endpoint",
        "milestone",
        "digest",
    ],
)
def test_mismatched_retry_is_rejected(sources, field):
    _, retry, _, cases, _ = sources
    case = cases[0]
    source = retry / "prepare" / (pushing_retry._case_id(case) + ".json")
    target = retry / pushing_retry._path(512, case) / "decision.json"
    frozen, record = read_json(source), read_json(target)
    label = record["label"]
    if field == "solver":
        frozen["cfg"]["solver"]["rtol"] *= 2
    elif field == "hash":
        frozen["original"]["anchor"][0] += 1
    elif field == "spec":
        frozen["spec"]["prefix"][0][1] += 0.01
    elif field == "step":
        label["diagnostics"]["accepted_steps"] = 513
    elif field == "budget":
        record["cap"] = 2048
    elif field == "skipped":
        record["executed"] = False
    elif field == "failed":
        label.update(accepted=False, reason="integration")
    elif field == "query":
        label["query"][0] += 1
    elif field == "bounds":
        label["actions"][0][1] = 0.25001
    elif field == "endpoint":
        label["endpoint_error"] = 1e-4
    elif field == "milestone":
        label["diagnostics"]["bounded_progress"]["128"] = 0.9
    elif field == "digest":
        label["proposal_digest"] = "unpaired"
    write_json(source, frozen)
    write_json(target, record)
    with pytest.raises(ValueError):
        freeze(*sources)


@pytest.mark.parametrize("field", ["duplicate", "hole", "extra", "window", "cohort", "shooting"])
def test_original_coverage_order_and_query_must_match(sources, field):
    parent, retry, _, cases, _ = sources
    if field in ("duplicate", "hole", "extra"):
        if field == "hole":
            cases.pop()
        else:
            cases.append(dict(cases[0], id=0 if field == "extra" else cases[0]["id"]))
        selection = retry / "prepare/selection.json"
        write_json(selection, dict(read_json(selection), cases=cases))
    elif field == "cohort":
        path = parent / _student("constrained", 50)["id"] / "cohort.json"
        write_json(path, dict(read_json(path), ids=[2, 0, 3]))
    else:
        task = _student("shooting" if field == "shooting" else "constrained", 50)
        path = parent / task["id"] / "windows.npz"
        with np.load(path, allow_pickle=False) as src:
            arrays = dict(src)
        if field == "window":
            arrays["u"][0, 0, 0] = 0.01
        else:
            # Even a self-consistent shooting archive fails if its query diverges from PATCH.
            journal = parent / task["depends"][1] / "candidates.jsonl"
            records = [json.loads(line) for line in journal.read_text().splitlines()]
            records[1]["value"]["query"][0] += 1
            records[1]["hash"] = digest(records[1]["value"])
            journal.write_text("\n".join(map(encode, records)) + "\n")
            arrays["x"][1, 0] += 1
        np.savez(path, **arrays)
    with pytest.raises(ValueError):
        freeze(*sources)


def test_incomplete_ccil_bank_cannot_be_used_as_full_control(sources):
    parent = sources[0]
    task = _student("shooting", 50)
    folder = parent / task["id"]
    # Remove one accepted row consistently from the shooting cohort and its journal.
    journal = parent / task["depends"][1] / "candidates.jsonl"
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    records[1]["value"].update(accepted=False, reason="endpoint")
    records[1]["hash"] = digest(records[1]["value"])
    journal.write_text("\n".join(map(encode, records)) + "\n")
    path = folder / "cohort.json"
    write_json(path, dict(read_json(path), ids=[0, 2, 3]))
    with np.load(folder / "windows.npz", allow_pickle=False) as archive:
        rows = {k: v[[0, 2, 3]] for k, v in archive.items()}
    np.savez(folder / "windows.npz", **rows)
    with pytest.raises(ValueError, match="CCIL-MS did not cover"):
        freeze(*sources)


def _plan(*flags):
    from experiments.peano import design
    from experiments.peano.__main__ import parser

    return design.build(parser().parse_args(list(flags)))


def _seal(root, plan):
    # Populate every task receipt, with placeholders for unused outputs.
    write_json(root / "plan.json", plan)
    receipts = {}
    for key, parents in state.dependencies(plan).items():
        write_json(root / key / "placeholder.json", {})
        row = dict(
            run_id=plan["run_id"],
            task=key,
            parents={p: receipts[p] for p in parents},
            files=state.files(root / key),
        )
        receipts[key] = digest(row)
        write_json(state.marker(root, key), dict(row, checksum=receipts[key]))


def _dummy_checkpoint(path, rng=3, step=2500):
    import torch

    last = dict(step=step, examples=128 * step, added_examples=64 * step)
    torch.save(dict(rng=torch.tensor([rng]), curve=[last], step=step), path)


@pytest.fixture
def sealed(sources):
    parent, retry, _, cases, root = sources
    plan = _plan(
        "plan", "pushing", "--constrained", "--profile", "full", "--seeds", "17", "--shards", "2"
    )
    cfg = pushing.settings(plan["config"])
    base = parent / pushing.base_id(17)
    write_json(base / "handoffs.json", [["invented"]])
    (base / "policy.pt").write_bytes(b"frozen mock")
    for t in plan["stages"][1]["tasks"]:
        if t["method"] == "constrained":
            radius = t["pulse_mm"]
            sub = dict(cfg, pulse_mm=radius, train_pulse=radius / 1000, geometry="standard")
            write_json(parent / t["id"] / "condition.json", dict(job=t, cfg=sub))
    for radius in bounds.PULSES:
        _dummy_checkpoint(parent / _student("shooting", radius)["id"] / "policy.pt")
    _dummy_checkpoint(parent / _student("constrained", 25)["id"] / "policy.pt")
    _seal(parent, plan)
    retry_plan = _plan("plan", "pushing", "--profile", "full", "--retry-from", str(parent))
    write_json(retry / "prepare/selection.json", dict(source=plan["run_id"], cfg=cfg, cases=cases))
    _seal(retry, retry_plan)
    return parent, retry, root


def _flags(path):
    return ["pushing", "--profile", "full", "--refit-from", str(path)]


def test_read_only_plan_and_source_guards(sealed, monkeypatch):
    from experiments.peano import design

    parent, retry, root = sealed
    original = state.files(parent), state.files(retry)
    flags = _flags(retry)
    p = _plan("submit", *flags, "--out", str(root), "--wandb", "online")
    assert [s["gpu"] for s in p["stages"]] == [False, True, False]
    jobs = p["stages"][1]["tasks"]
    assert [(t["pulse_mm"], t["added"]) for t in jobs] == [(50, [1]), (80, [1, 3])]
    assert all(t["depends"] == ["prepare"] for t in jobs)
    assert p["stages"][2]["tasks"][0]["depends"] == ["prepare", *(t["id"] for t in jobs)]
    assert original == (state.files(parent), state.files(retry)) and not root.exists()
    for path in (parent, parent / "copy", retry, retry / "sub", parent.parent):
        with pytest.raises(ValueError, match="separate"):
            _plan("submit", *flags, "--out", str(path))
    with pytest.raises(ValueError, match="completed constrained"):
        _plan("plan", *_flags(parent))
    with pytest.raises(ValueError, match="GPU partition"):
        _plan("plan", *flags, "--partition", "aiq")
    for other in (["--confirm"], ["--intermediate"], ["--seeds", "18"], ["--horizons", "16"]):
        with pytest.raises(ValueError, match="inherit"):
            _plan("plan", *flags, *other)
    with pytest.raises(ValueError, match="requires pushing"):
        _plan("plan", "pushing", "--refit-from", str(retry))
    software = design.software()
    monkeypatch.setattr(design, "software", lambda: software)
    software["dependencies"]["torch"] = "other"
    with pytest.raises(ValueError, match="torch version"):
        _plan("plan", *flags)
    software["core"] = "other"
    with pytest.raises(ValueError, match="rechunk code"):
        _plan("plan", *flags)


def test_wrong_or_incomplete_decision_cannot_schedule_training(sealed):
    _, retry, _ = sealed
    flags = _flags(retry)
    path = next((retry / "cap512").rglob("decision.json"))
    row = read_json(path)
    row["label"]["accepted"] = False
    write_json(path, row)
    with pytest.raises(ValueError, match="artifacts"):
        _plan("plan", *flags)
    _seal(retry, state.load(retry))
    with pytest.raises(ValueError, match="full coverage"):
        _plan("plan", *flags)
    state.marker(retry, "cap2048/s17/r080/p003").unlink()
    with pytest.raises(ValueError, match="Missing completed"):
        _plan("plan", *flags)


def test_refit_dispatch_uses_frozen_base_and_recovered_targets(sealed, monkeypatch):
    from experiments.peano import pushing_refit, pushing_refit_report, worker
    from rechunk.io import seed
    from rechunk.recovery import students, telemetry

    parent, retry, root = sealed
    before = state.files(parent), state.files(retry)
    plan = _plan("plan", *_flags(retry))
    write_json(root / "plan.json", plan)
    config = dict(plan["config"], run_id=plan["run_id"], device="mock")
    monkeypatch.setattr(worker, "_configure", lambda cfg: None)
    monkeypatch.setattr(pushing_jobs, "check_groups", lambda groups, cfg: None)
    monkeypatch.setattr(telemetry.Logger, "movie", lambda *a, **kw: None)
    monkeypatch.setattr(pushing_jobs, "_cohort", lambda *a: pytest.fail("read old training bank"))
    base_ck = {"step": 5000}
    calls = []

    def load(cfg, path, device):
        assert path == root / "prepare" / pushing.base_id(17) / "policy.pt"
        assert path.read_bytes() == b"frozen mock"
        return base_ck, None

    def train(cfg, examples, extra, key, device, out, log, parent, *, two_windows):
        assert parent is base_ck and not two_windows and key == seed("post", 17)
        assert cfg["post_steps"] == 2500 and cfg["policy_batch"] == 128
        x, u = extra
        assert np.array_equal(x[:, 0], np.arange(4))
        np.testing.assert_array_equal(u[:, 0, 0], np.arange(4) / 100)
        calls.append(cfg["pulse_mm"])
        _dummy_checkpoint(out / "policy.pt")
        return "mock"

    def evaluate(cfg, data, net, key, name, groups, out):
        assert (
            groups == [["invented"]] and key == 17 and net == "mock" and name == "Constrained PATCH"
        )
        rows = [
            dict(type=t, success=True, final_success=False, min_goal_error=0.2, dx=0, dy=0)
            for t in ("natural", "nominal", "controlled")
        ]
        return rows, {"contact": (0, [])}

    monkeypatch.setattr(students, "load", load)
    monkeypatch.setattr(students, "_windows", lambda *a: None)
    monkeypatch.setattr(students, "train", train)
    monkeypatch.setattr(students, "evaluate", evaluate)
    monkeypatch.setattr(
        pushing_refit_report, "run", lambda r, c, t: write_json(r / t["id"] / "mock.json", {})
    )
    base = root / "prepare" / pushing.base_id(17)
    for stage in plan["stages"]:
        for task in stage["tasks"]:
            deps = state.verify(root, plan, keys=task["depends"])
            worker._one(root, config, task, {k: deps[k] for k in task["depends"]})
    assert len(state.verify(root, plan, require_all=True)) == 4
    assert calls == [50, 80]
    assert before == (state.files(parent), state.files(retry))
    student = plan["stages"][1]["tasks"][0]
    out = root / student["id"]
    assert read_json(out / "cohort.json")["ids"] == [0, 1, 2, 3]
    assert read_json(out / "condition.json")["added_ids"] == [1]
    assert read_json(out / "tracking.json")["group"] == "peano-pushing-refit-" + plan["run_id"][:12]
    cfg = pushing.settings(config)
    _dummy_checkpoint(out / "policy.pt", rng=4)
    with pytest.raises(ValueError, match="RNG"):
        pushing_refit.check_training(root / "prepare", student, cfg, out)
    _dummy_checkpoint(out / "policy.pt", step=500)
    with pytest.raises(ValueError, match="budget"):
        pushing_refit.check_training(root / "prepare", student, cfg, out)
    bank = read_json(base / bounds.bank_name(50))
    with pytest.raises(ValueError, match="different recovered"):
        pushing_refit.cohort(root / "prepare", dict(student, added=[3]), bank)
    with pytest.raises(ValueError, match="incomplete training bank"):
        pushing_refit.cohort(root / "prepare", student, bank[::-1])


def test_expected_full_refit_schedule():
    from experiments.peano import design, pushing_refit

    plan = _plan("plan", "pushing", "--constrained", "--profile", "full")
    cases = [
        dict(seed=s, pulse_mm=r, id=i)
        for s in range(3321, 3326)
        for r in bounds.PULSES
        if r != 25 or s == 3324
        for i in [3]
    ]
    stages = pushing_refit._stages(plan, cases)
    design.validate(stages)
    assert [len(s["tasks"]) for s in stages] == [1, 11, 1]
    assert [len(design.batches(s, plan["slurm"])) for s in stages] == [1, 3, 1]
