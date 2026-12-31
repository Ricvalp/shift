"""Verify all source artifacts without importing the simulator or loading a network."""

from pathlib import Path

import numpy as np

from experiments.boundary import store
from experiments.pendulum_learned.report import METHODS
from experiments.pendulum_learned.source import source_inputs
from rechunk.artifacts import receipt
from rechunk.io import ROOT, digest, read_json, sha256

TARGETS = ("recorded", "replay")
SMOOTH = ("silu", "softplus", "tanh")
PRIMARY = 64


def cells(kinds):
    """Topologically ordered. Identical cells have the same ID in a staged or joint run."""
    result = {}
    for stage in ("a", "b1", "b3"):
        for kind in kinds:
            result[f"{stage}-{kind}"] = dict(
                stage=stage,
                kind=kind,
                activation="relu",
                analysis=stage == "a",
                needs={"a": [], "b1": [f"a-{kind}"], "b3": [f"a-{kind}", f"b1-{kind}"]}[stage],
            )
    for act in SMOOTH:
        result[f"fit-{act}"] = dict(
            stage="b2", kind="standard", activation=act, analysis=True, needs=["a-standard"]
        )
        result[f"b2-{act}"] = dict(
            stage="b2",
            kind="standard",
            activation=act,
            analysis=False,
            needs=[f"fit-{act}", "b1-standard"],
        )
    return dict(sorted(result.items(), key=lambda item: item[1]["stage"]))


def requested(graph, stages):
    needed = {n for n, c in graph.items() if c["stage"] in stages}
    for name in reversed(graph):
        if name in needed:
            needed.update(graph[name]["needs"])
    return [n for n in graph if n in needed]


def methods(cell):
    return ("tube",) if cell["stage"] == "b3" else METHODS


def _check_exact(r, start, data, bank, anchor):
    t = start["time"]
    endpoint = data["x"][start["episode"], t + PRIMARY]
    if (
        r["kind"] != "proposal"
        or r["anchor"] != anchor
        or start["anchor"] != anchor
        or r["time"] != t
        or r["episode_id"] != start["episode_id"]
        or r["query"] != start["query"]
        or r["restart"] != 0
        or r["first"] != r["model_valid"]
        or not np.array_equal(endpoint, r["recorded"])
        or r["target"] != r["recorded"]
    ):
        raise ValueError(f"Unmatched exact proposal for start {start['start']}")
    if not (r["first"] and r["valid"]):
        return None
    u, x = np.asarray(r["actions"]), np.asarray(r["actual"])
    if (
        u.shape != (PRIMARY, 1)
        or x.shape != (PRIMARY + 1, 2)
        or not np.isfinite(u).all()
        or not np.isfinite(x).all()
        or abs(u).max() > 3
        or not r["envelope_ok"]
        or r["winding_change"] != 0
        or max(abs(x[:, 1]).max(), r["model_max_speed"]) > bank["envelope"]
        or not all(
            0 <= r[f] <= bank["epsilon"] for f in ("model_miss", "end_error", "refined_miss")
        )
        or not np.array_equal(x[0], start["query"])
        or not np.allclose(x[-1], endpoint, rtol=0, atol=4e-6)
    ):
        raise ValueError(f"Invalid exact correction for start {start['start']}")
    return u


def _exact(root, bank, data):
    meta = read_json(root / "manifest.json")
    if meta["profile"] != "full" or meta["experiment"] != "pendulum-boundary":
        raise ValueError("Expected the archived full boundary study")
    seen = {}
    _, prep = store.ready(root, meta, "prepare", seen)
    original = read_json(root / "prepare/bank.json")
    if not {"bank.json", "d3.npz"} <= prep["files"].keys() or any(
        original[k] != v for k, v in bank.items()
    ):
        raise ValueError("Boundary and learned experiments have different query banks")
    with np.load(root / "prepare/d3.npz", allow_pickle=False) as archive:
        if any(not np.array_equal(archive[k], data[k]) for k in ("train_ids", "x", "u")):
            raise ValueError("Expert trajectories do not match")
    attempts, success = set(), {}
    for anchor in sorted({s["anchor"] for s in bank["starts"]}):
        name = f"methods/d3c3s3/a{anchor:02d}"
        task, done = store.ready(root, meta, name, seen)
        spec = task["spec"]
        if (spec["D"], spec["C"], spec["S"], spec["protocol"], spec["gravity_offset"]) != (
            3,
            3,
            3,
            "recorded",
            0,
        ) or "records.jsonl.gz" not in done["files"]:
            raise ValueError(f"Wrong exact-dynamics condition for {name}")
        for r in store.records(root / name):
            if r.get("method") != "constrained" or r["horizon"] != PRIMARY:
                continue
            j = r["start"]
            if j in attempts or not 0 <= j < len(bank["starts"]):
                raise ValueError(f"Duplicate or invalid exact proposal {j}")
            attempts.add(j)
            u = _check_exact(r, bank["starts"][j], data, bank, anchor)
            if u is not None:
                success[j] = u
    if attempts != set(range(len(bank["starts"]))) or len(success) != 279:
        raise ValueError("Expected the archived 400 proposals with 279 verified corrections")
    lineage = dict(
        path=str(root.resolve()),
        manifest=digest(meta),
        receipts=digest({k: d["checksum"] for k, (_, d) in seen.items()}),
    )
    return success, lineage


def _frozen(root, source, bank):
    if read_json(root / "manifest.json") != source:
        raise ValueError("Learned-model manifest does not match the reference code, data or fits")
    parents = source["source"]["parents"]
    models = {}
    for name, cell in source["cells"].items():
        path = root / name
        ident = digest([dict(source, cell=name), parents])
        done = receipt(path, ident)
        if (
            done["parents"] != parents
            or not {"model.pt", "fit.json", "bank.json", "frozen.json", "attempts.csv", "run.json"}
            <= done["files"].keys()
        ):
            raise ValueError(f"Incomplete or unrelated model {name}")
        kind = cell["kind"]
        binding = dict(model=done["files"]["model.pt"], bank=digest(bank))
        fit = read_json(path / "fit.json")
        if (
            read_json(path / "frozen.json") != binding
            or read_json(path / "bank.json") != bank
            or read_json(path / "run.json")["id"] != ident
            or (fit["kind"], fit["seed"], fit["selection"], fit["final"]["updates"])
            != (kind, source["seed"], "last", source["cfg"]["wm_updates"])
            or (kind == "ccil" and binding["model"] != source["source"]["ccil"])
        ):
            raise ValueError(f"Wrong frozen checkpoint or bank for {name}")
        models[kind] = dict(
            path=str(path.resolve()),
            receipt=done["checksum"],
            model=binding["model"],
            attempts=done["files"]["attempts.csv"],
        )
    return models


def inputs(args):
    source, bank, data = source_inputs(args.source, "full")
    models = _frozen(args.learned, source, bank)
    corrections, boundary = _exact(args.boundary, bank, data)
    if args.profile == "check":
        bank = dict(bank, starts=bank["starts"][:8])
        corrections = {k: v for k, v in corrections.items() if k < 8}
    meta = {k: source[k] for k in ("experiment", "device", "seed", "cfg", "dependencies", "code")}
    paths = Path(__file__).parent.glob("*.py")
    meta.update(
        schema=1,
        profile=args.profile,
        cells=cells(source["cfg"]["kinds"]),
        source=source["source"],
        learned_manifest=digest(source),
        models=models,
        boundary=boundary,
        extension={str(p.relative_to(ROOT)): sha256(p) for p in paths},
        comparison=dict(
            starts=len(bank["starts"]),
            bank=digest(bank),
            primary=PRIMARY,
            exact_successes=len(corrections),
            corrections=digest(corrections),
            targets=list(TARGETS),
            torque_limit=3,
            epsilon=bank["epsilon"],
            envelope=bank["envelope"],
            physical_target="recorded",
            selection="first model-valid restart, shortest accepted horizon",
        ),
    )
    meta["group"] = f"pendulum-ab-{args.profile}-{digest(meta)[:10]}"
    return meta, bank, data, corrections
