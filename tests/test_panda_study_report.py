"""Small synthetic archives for the Panda study report. No rollouts or training."""

import csv
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from rechunk.io import read_json, write_json

pytest.importorskip("mujoco")
pytest.importorskip("torch")
pytest.importorskip("PIL")

from experiments.panda import study_report as report  # noqa: E402


@pytest.fixture(autouse=True)
def demo(monkeypatch):
    qpos = np.zeros((151, 16))
    qpos[:, 11:13] = [0.03, 1]
    ref = dict(
        qpos=qpos,
        qvel=np.zeros((151, 15)),
        ctrl=np.zeros((151, 8)),
        u=np.zeros((150, 8)),
        target=np.array([0, 0, 0.3]),
    )
    monkeypatch.setattr(report.study_data, "reference", lambda: ref)


def _bank(cfg):
    state = dict(
        qpos=np.zeros(16), qvel=np.zeros(15), ctrl=np.zeros(8), qacc_warmstart=np.zeros(15)
    )
    state["qpos"][11:13] = [0.03, 1]
    bank = []
    for phase, t in {"reset": -4, **report.study_data.EVAL}.items():
        offsets = [(None, None)]
        if phase != "reset":
            offsets.extend(product(cfg["grid_mm"], repeat=2))
        for dx, dy in offsets:
            kind = "reset" if phase == "reset" else ("natural" if dx is None else "controlled")
            for draw in range(cfg["eval_draws"]):
                bank.append(
                    dict(
                        id=str(len(bank)),
                        phase=phase,
                        kind=kind,
                        q=t + 4,
                        draw=draw,
                        dx_mm=dx,
                        dy_mm=dy,
                        state=state,
                    )
                )
    return bank


def _fixture(root, cfg):
    (root / "collection").mkdir()
    (root / "collection/yield.md").write_text("Teacher yield here.")
    for fit in cfg["seeds"]:
        bank = _bank(cfg)
        write_json(root / "base" / f"s{fit}" / "handoffs.json", bank)
        candidates = {
            method: dict(ok=method != "constrained" or fit != 2, u=np.full((8, 8), 0.1 * j))
            for j, method in enumerate(("lift", "direct", "constrained", "shooting"), 1)
        }
        proposals = [dict(id="x", q=44, obs=np.ones(51), results=candidates)]
        write_json(root / "collection" / f"s{fit}.json", proposals)
        for policy in cfg["policies"]:
            folder = root / "student" / f"s{fit}" / policy
            ids, extra = report.study_jobs.examples(
                report.study_data.reference(), proposals, policy
            )
            fallback = policy not in ("frozen", "continued") and not ids
            write_json(folder / "cohort.json", dict(ids=ids, fallback=fallback))
            if extra is not None:
                np.savez(folder / "added.npz", obs=extra[0], actions=extra[1])
            trials = []
            for q in sorted({r["q"] for r in bank}):
                group = [r for r in bank if r["q"] == q]
                n, frames = len(group), 151 - q
                paths = {k: np.tile(a, (n, frames, 1)) for k, a in group[0]["state"].items()}
                paths.update(
                    action=np.zeros((n, frames - 1, 8)),
                    finger_force=np.zeros((n, frames, 2)),
                    contact=np.zeros((n, frames, 2), dtype=bool),
                    target=np.tile([0, 0, 0.3], (n, 1)),
                )
                for i, r in enumerate(group):
                    win = r["kind"] == "natural" or (
                        r["kind"] == "controlled"
                        and not fallback
                        and (
                            policy in ("lift", "constrained")
                            or (policy == "shooting" and r["phase"] == "lift")
                        )
                    )
                    if win:
                        paths["qpos"][i, -11:, 11] = 0.3
                for r, score in zip(group, report.study_policy.scores(paths), strict=True):
                    trials.append(dict(score, **{k: r[k] for k in report.IDENTITY}))
                np.savez(folder / f"paths-{q}.npz", **paths)
            write_json(folder / "trials.json", trials)


def _records(path, keys):
    with path.open() as f:
        return {tuple(r[k] for k in keys): r for r in csv.DictReader(f)}


@pytest.mark.parametrize("seeds,grid,draws", [([1], [0], 1), ([1, 2], [-3, 0, 3], 2)])
def test_reporting_rescores_full_banks_and_keeps_empty_pools(tmp_path, seeds, grid, draws):
    cfg = dict(seeds=seeds, policies=list(report.NAMES), eval_draws=draws, grid_mm=grid)
    _fixture(tmp_path, cfg)
    out = tmp_path / "report"
    out.mkdir()
    images, logged = {}, {}
    tracker = SimpleNamespace(
        send=lambda fn: fn(SimpleNamespace(log=images.update), SimpleNamespace(Image=str))
    )
    log = SimpleNamespace(metrics=lambda prefix, row: logged.update({prefix: row}), tracker=tracker)
    report.report(tmp_path, cfg, out, log)
    data = _records(out / "summary.csv", ["policy", "split"])
    assert int(data["continued", "controlled"]["trials_per_fit"]) == 3 * len(grid) ** 2 * draws
    assert float(data["continued", "natural"]["success"]) == 1
    assert float(data["continued", "reset"]["success"]) == 0
    assert float(data["shooting", "controlled"]["success"]) == pytest.approx(1 / 3)
    assert float(data["shooting", "lift"]["success"]) == 1
    assert float(data["constrained", "controlled"]["success"]) == 1
    assert float(data["constrained", "controlled"]["operational_success"]) == 1 / len(seeds)
    paired = _records(out / "paired.csv", ["policy", "comparator", "split"])
    vs = paired["lift", "shooting", "controlled"]
    assert float(vs["delta_pp"]) == pytest.approx(200 / 3)
    assert bool(vs["lo_pp"]) == (len(seeds) > 1)
    assert paired["constrained", "continued", "controlled"]["lo_pp"] == ""
    for p, other in report.MATCHED:
        assert float(paired[p, other, "controlled"]["delta_pp"]) == 0
    assert "paired/controlled/lift_vs_shooting" in logged
    assert set(images) == {f"figures/hold-{p}" for p in report.study_data.EVAL}
    for path in images.values():
        with report.Image.open(path) as image:
            image.verify()
    assert (out / "report.md").read_text().endswith("Teacher yield here.")


def test_t_interval_uses_fit_differences_and_marks_all_fallbacks():
    rows = [
        dict(seed=i, comparator="continued", trials=100, delta_pp=d, fallback=i == 2)
        for i, d in enumerate([10, 30, -40])
    ]
    (result,) = report._summary(rows, ("comparator",), [0, 1, 2])
    assert result["delta_pp"] == 20 and result["operational_delta_pp"] == 0
    assert result["fallback_seeds"] == [2]
    assert result["lo_pp"] == pytest.approx(20 - 12.7062047 * 10)
    assert result["hi_pp"] == pytest.approx(20 + 12.7062047 * 10)
    (result,) = report._summary(rows[-1:], ("comparator",), [2])
    assert result["delta_pp"] is None and result["lo_pp"] is None
    assert result["operational_delta_pp"] == -40


@pytest.mark.parametrize(
    "changed",
    ["id", "success", "qvel", "finger_force", "cohort", "bank", "actions", "obs", "acceptance"],
)
def test_changed_rows_or_trajectories_are_rejected(tmp_path, changed):
    cfg = dict(seeds=[1], policies=["shared_lift", "shared_direct"], eval_draws=1, grid_mm=[0])
    _fixture(tmp_path, cfg)
    folder = tmp_path / "student/s1/shared_direct"
    if changed in ("id", "success"):
        rows = read_json(folder / "trials.json")
        rows[0][changed] = "wrong" if changed == "id" else True
        write_json(folder / "trials.json", rows)
    elif changed in ("qvel", "finger_force"):
        with np.load(folder / "paths-0.npz") as archive:
            arrays = dict(archive)
        arrays[changed][0, 0, 0] += 1
        np.savez(folder / "paths-0.npz", **arrays)
    elif changed == "bank":
        path = tmp_path / "base/s1/handoffs.json"
        write_json(path, read_json(path)[:-1])
    elif changed == "acceptance":
        path = tmp_path / "collection/s1.json"
        proposals = read_json(path)
        proposals[0]["results"]["direct"]["ok"] = False
        write_json(path, proposals)
    elif changed in ("actions", "obs"):
        with np.load(folder / "added.npz") as archive:
            arrays = dict(archive)
        arrays[changed][0] += 0.1
        np.savez(folder / "added.npz", **arrays)
    else:
        write_json(folder / "cohort.json", dict(ids=["wrong"], fallback=False))
    with pytest.raises(ValueError):
        report.report(tmp_path, cfg, tmp_path / "out", None)
