"""Isolated software tests. No models, simulator, trajectory generation or figures."""

from types import SimpleNamespace
import json
import shlex
import subprocess
import sys
import numpy as np
import pytest
from rechunk import design, scheduler
from rechunk.__main__ import parser
from rechunk.artifacts import transaction, receipt, Journal
from rechunk.io import ROOT, seed, digest, write_json
from rechunk.study.coordinates import Scale, transitions
from rechunk.study.statistics import balanced, bootstrap
from rechunk.study.report import metrics
from rechunk.study.cohorts import design as cohorts
from rechunk.study.cohorts import examples, exposure


def fixture(profile="pilot", **patch):
    cfg = design.resolve(profile, patch)
    selection = design.preview_selection(cfg)
    return design.graph(profile, cfg, selection, "cuda:0", source="test", deps={"torch": "fixture"})


def test_cli_imports_are_inert():
    code = (
        "from rechunk.__main__ import parser; import sys; parser(); "
        "assert not set(sys.modules) & {'torch','numpy','pymunk','matplotlib','scipy','zarr'}"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=ROOT)
    with pytest.raises(SystemExit):
        parser().parse_args(["run", "m", "wm"])


def test_windows_and_suffix():
    data = np.arange(25)
    p, u, s = design.slices(5, 25)
    assert data[p].tolist() == [5, 6, 7, 8]
    assert data[u].tolist() == list(range(9, 17))
    assert data[s].tolist() == list(range(17, 25))
    for bad in (0, -1, 6):
        with pytest.raises(ValueError):
            design.slices(bad, 25)
    ep = SimpleNamespace(obs=np.arange(100).reshape(20, 5), actions=np.arange(38).reshape(19, 2))
    h, a, o, t = transitions(ep, 16, reset=True)
    assert t.tolist() == [0, 1, 2, 3]
    assert h[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]
    np.testing.assert_array_equal(a[-1], ep.actions[3:])
    np.testing.assert_array_equal(o[-1], ep.obs[-1])
    assert transitions(ep, 19) is None


def test_scale_roundtrip_constant_feature_and_no_split_leakage():
    ep = SimpleNamespace(obs=np.arange(100).reshape(20, 5), actions=np.zeros((19, 2)))
    scale = Scale.fit([ep])
    assert np.all(scale.scale[-2:] == 1.0)
    for f, n in [(scale.h, 12), (scale.o, 5), (scale.a, 2)]:
        x = np.arange(n * 3).reshape((3, n))
        np.testing.assert_allclose(f(f(x), True), x, atol=1e-12)
    c = design.resolve("pilot")
    s = design.preview_selection(c)
    with pytest.raises(ValueError, match="leakage"):
        design.graph("pilot", c, dict(s, refs=[s["val"][0]]), "cpu")
    with pytest.raises(ValueError, match="leakage"):
        design.graph("pilot", c, dict(s, val=[0]), "cpu")


def test_offline_manifest_and_ids():
    m = fixture()
    design.check(json.loads(json.dumps(m)))
    assert m == fixture()
    assert sum(map(len, m["rows"].values())) == 12
    assert len(m["evaluation"]["0"]) == 42
    assert m["manifest"] != fixture(seeds=[2])["manifest"]
    assert seed("a", 1) == seed("a", 1) != seed(1, "a")
    assert digest(dict(a=2, b=1)) == digest(dict(b=1, a=2))
    assert m["rows"]["labels"][-1]["span"] == [46, 64]
    assert len(fixture(proposals=10)["rows"]["labels"]) == 0
    with pytest.raises(ValueError):
        fixture(proposals=65)
    full = fixture("full")
    assert sum(map(len, full["rows"].values())) == 1755
    assert len(full["evaluation"]["0"]) == 1255
    assert full["rows"]["wm"][0] == fixture("full", refs=1)["rows"]["wm"][0]
    m["cfg"]["heun"] = 0
    with pytest.raises(ValueError):
        design.check(m)


def test_sbatch_quoting_and_arrays():
    m = fixture()
    args = parser().parse_args(
        [
            "submit",
            "plan with $.json",
            "labels",
            "--root",
            "output dir",
            "--partition",
            "gpuq",
            "--data",
            "dir a's",
            "--cap",
            "2",
        ]
    )
    assert scheduler.commands(m, "labels", [], args) == []
    single = scheduler.commands(m, "labels", [2], args)
    assert single[-5] == "2" and not any(s.startswith("--array") for s in single)
    assert shlex.split(shlex.join(single)) == single
    array = scheduler.commands(m, "labels", [0, 2], args, ["123", "456"])
    assert "--array=0,2%2" in array and "--dependency=afterok:123:456" in array
    assert "--gres=gpu:h200:1" in array and "--partition=gpuq" in array
    assert array[-2] == m["manifest"] and array[-1] == "new"
    assert scheduler.job_id("111;site\n") == "111"
    with pytest.raises(ValueError):
        scheduler.job_id("you got 111")
    with pytest.raises(IndexError):
        scheduler.commands(m, "labels", [-1], args)


def test_mock_afterok_and_no_submit_from_plan(tmp_path, monkeypatch):
    m = fixture()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hpc/logs").mkdir(parents=True)
    monkeypatch.setattr(scheduler, "versions", lambda: m["dependencies"])
    monkeypatch.setattr(scheduler, "code_id", lambda: m["code"])
    monkeypatch.setattr("rechunk.pusht.load_selection", lambda root: dict(fingerprint=m["data"]))
    calls = []

    def mock(argv, **opts):
        calls.append(argv)
        return SimpleNamespace(stdout=str(110 + len(calls)) + ";cluster")

    monkeypatch.setattr(scheduler.subprocess, "run", mock)
    a = parser().parse_args(["submit", "x.json", "diagnostic"])
    scheduler.plan(m, a)
    assert not calls
    scheduler.submit(m, a)
    assert len(calls) == 5
    assert "--dependency=afterok:111:112" in calls[2]
    assert "--dependency=afterok:113:114" in calls[4]
    with pytest.raises(ValueError, match="full"):
        scheduler.submit(fixture("full"), a)


def test_atomic_fail_resume_and_torn_record(tmp_path):
    p = tmp_path / "journal" / "example"
    with pytest.raises(RuntimeError):
        with transaction(p, "x", {}, {}, False):
            raise RuntimeError("interrupt")
    assert (p / "FAILED.json").exists() and not (p / "DONE.json").exists()
    with transaction(p, "x", {}, {}, True):
        write_json(p / "data.json", {"test": 1})
    assert "data.json" in receipt(p, "x")["files"]
    (p / "data.json").write_text("edited")
    with pytest.raises(ValueError):
        receipt(p, "x")
    j = Journal(tmp_path / "pending")
    j.get("a", lambda: "accepted")
    with j.path.open("a") as f:
        f.write('{"torn"')
    k = Journal(j.path)
    assert k.get("a", lambda: pytest.fail("repeated")) == "accepted"
    assert k.get("b", lambda: "rejected") == "rejected"


def test_crossed_pairing_and_missingness():
    x = np.arange(2 * 3 * 2 * 4 * 2, dtype=float).reshape(2, 3, 2, 4, 2, 1)
    y = np.concatenate((x, x + 5), axis=-1)
    y[:, 2, 0] = np.nan
    reps = bootstrap(y, 32, 12)
    np.testing.assert_allclose(reps[:, 1] - reps[:, 0], 5.0)
    assert balanced(y)[0] == pytest.approx(np.mean([np.nanmean(y[:, j, ..., 0]) for j in range(3)]))
    with pytest.raises(ValueError, match="replicated"):
        bootstrap(y[:1], 32, 12)
    y[0, 0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Missingness"):
        bootstrap(y, 2, 3)


def test_dummy_aggregate_intersection_and_zero_offset():
    c = dict(grid=[-1, 0, 1], seeds=[1], refs_list=[1], phases=["slot"], bootstrap=10)
    arms = [
        "base",
        "bc",
        "ccil",
        "dup_ccil",
        "x.paired.direct",
        "x.paired.lift",
        "x.paired.copied",
        "x.paired.dup_lift",
    ]
    x = np.ones((1, 1, 1, 9, 2, len(arms)))
    x[:, :, :, 4, :, :] = 0.0
    summary, pairs, groups, cells = metrics(
        c, {"controlled": dict(recovery=x, conditional=x)}, arms, {"x.paired.lift"}, False
    )
    assert summary[0]["recovery"] == pytest.approx(8 / 9)
    assert summary[-1]["recovery"] == 0 and not summary[0]["resamples"]
    assert len(cells) == 9 * len(arms) and groups
    assert all(r["difference"] is None for r in pairs if r["arm"] == "x.paired.lift")


def test_supervision_source_matching():
    ep = SimpleNamespace(history=lambda q: np.full(12, q), actions=np.arange(60).reshape(30, 2))
    rows = [
        dict(
            id=str(i) + m,
            proposal=i,
            draw=i,
            t=i + 1,
            condition="c",
            method=m,
            accepted=True,
            label=dict(h=np.full(12, -i), chunk=np.full((16, 2), -1)),
        )
        for m, indices in (("lift", [2, 0, 1]), ("direct", [1, 0]))
        for i in indices
    ]
    specs = {n: (k, v) for n, k, v in cohorts(rows, ["c"], False, 0)}
    assert [r["draw"] for r in specs["c.paired.lift"][1]] == [0, 1]
    assert [r["draw"] for r in specs["c.paired.direct"][1]] == [0, 1]
    h, c = examples(ep, *specs["c.attempt.copied"])
    np.testing.assert_array_equal(h[-1], np.full(12, -2))
    np.testing.assert_array_equal(c[-1], ep.actions[7:23])
    dup = examples(ep, *specs["c.attempt.dup_lift"])
    assert dup[0][-1, 0] == 7
    assert exposure(examples(ep, *specs["ccil"])) == ("bc", 0)


def test_complete_bank_and_equal_count():
    from rechunk.study.cohorts import validate_bank
    from rechunk.study.report import contrasts

    cfg = design.resolve("pilot", dict(screen=1, proposals=2))
    rows = []
    for draw in range(2):
        for cond in ("natural", "assisted", "shared"):
            methods = (
                ["ccil"]
                if cond == "shared"
                else ["lift", "direct"] + (["fixed"] if draw == 0 else [])
            )
            for method in methods:
                pid = cond + str(draw)
                rows.append(
                    dict(
                        draw=draw,
                        t=draw + 1,
                        id=digest([pid, method]),
                        proposal=pid,
                        condition=cond,
                        accepted=method != "direct" or draw == 0,
                        label={"fixture": 1},
                        reasons=[],
                        method=method,
                    )
                )
    validate_bank(cfg, rows)
    with pytest.raises(ValueError):
        validate_bank(cfg, rows[:-1])
    with pytest.raises(ValueError):
        validate_bank(cfg, rows + [rows[0]])
    spec = {name: (kind, group) for name, kind, group in cohorts(rows, cfg["conditions"], True, 17)}
    assert len(spec) == 35 and all(len(g) == 1 for n, (_, g) in spec.items() if ".count." in n)
    assert ("natural.count.lift", "natural.count.ccil") in contrasts(["base", *spec])


def test_guide_shell_syntax_and_cli_names():
    import re

    from experiments.pushing_horizons.__main__ import arguments as horizon_args

    # Parse only. No scientific command or shell block is executed.
    cli = parser()
    for path in [ROOT / "RUN_PHASE1.md", *(ROOT / "docs").glob("*.md")]:
        for block in re.findall(r"```bash\n(.*?)```", path.read_text(), re.S):
            subprocess.run(["bash", "-n"], input=block, check=True, text=True)
            # Bash joins continued command lines before splitting the arguments.
            for line in block.replace("\\\n", "").splitlines():
                line = line.removeprefix("# ")
                if line.startswith("python -m experiments.pushing_horizons "):
                    horizon_args(shlex.split(line)[3:])
                    continue
                if not line.startswith("python -m rechunk "):
                    continue
                args = shlex.split(line.split(" > ")[0])[3:]
                parsed = cli.parse_args(
                    [{"$PART": "aiq", "$row": "0", "$DEV_ID": "7"}.get(a, a) for a in args]
                )
                assert callable(parsed.func)


def test_pulse_reuses_all_upstream_tasks():
    baseline = fixture()
    impulse = fixture(pulse="impulse")
    for stage in design.STAGES[:-1]:
        assert baseline["rows"][stage] == impulse["rows"][stage]
    assert baseline["rows"]["eval"] != impulse["rows"]["eval"]
    strict = fixture(strict=True)
    for stage in ("wm", "base", "bank"):
        assert baseline["rows"][stage] == strict["rows"][stage]
    for stage in design.STAGES[3:]:
        assert baseline["rows"][stage] != strict["rows"][stage]
