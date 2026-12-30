"""Plan whole anchors and execute in deterministic order in fresh CPU processes."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

from rechunk.artifacts import lock
from rechunk.io import atomic, digest, read_json, sha256, write_json, write_text
from rechunk.recovery import telemetry

from . import design as d
from . import evaluate, history, store


def select(args, anchor):
    k, n = args.shard
    return (args.anchors is None or anchor in args.anchors) and anchor % n == k


def jobs(meta, stage, bank, args):
    cohort = d.cohort(meta, bank)
    for spec in d.cells(stage, args.cells, args.expanded):
        for a in sorted({s["anchor"] for s in cohort}):
            if not select(args, a):
                continue
            focused = a in bank["focus"] or meta["debug_start"] is not None
            if stage in ("mismatch", "margin", "sensitivity") and not focused:
                continue
            hs = d.FOCUS if stage in ("mismatch", "sensitivity") else meta["horizons"]
            if stage == "directions":
                hs = [b for b in hs if b > 1]
            yield dict(
                name=f"{stage}/{spec.tag}/a{a:02d}",
                stage=stage,
                anchor=a,
                spec=spec.spec(),
                horizons=hs,
                methods=d.methods(stage, spec, focused),
                starts=[s["start"] for s in cohort if s["anchor"] == a],
            )


def _spec(task):
    return d.Cell(**{k: task["spec"][k] for k in ("D", "C", "S", "gravity_offset", "protocol")})


@lru_cache(maxsize=2)
def _load(path):
    return history.load_arrays(path)


@lru_cache(maxsize=2)
def _policy(path, study):
    meta = read_json(path.parent.parent / "manifest.json")
    if digest(meta) != study:
        raise ValueError("Changed BC study")
    return evaluate.load_policy(meta["cfg"], path)


def _work(root, meta, resume, job):
    task, parents = job
    stage = task["stage"]
    folder = root / "prepare"

    def compute(dest):
        if stage == "scaling":
            from . import scaling

            key = task["key"]
            is_panel = key == "panel"
            scaling.run(
                key,
                dest,
                bank=read_json(folder / "bank.json") if is_panel else None,
                data=_load(folder / "d3.npz") if is_panel else None,
                pilot=meta["profile"] == "pilot",
                panel=root / "scaling/panel" if key.startswith("w") else None,
            )
            return
        spec = _spec(task)
        bank = read_json(folder / "bank.json")
        if stage in ("paths", "utility"):
            rows = store.records(root / task["source"])
            if stage == "paths":
                stream = evaluate.failed_paths(rows, meta, bank, spec)
            else:
                bc = _policy(root / "bc" / f"d{spec.D:g}", digest(meta))
                stream = evaluate.utility(rows, meta, spec, bc)
        else:
            orig = _load(folder / "d3.npz")
            data = orig if spec.D == 3 else _load(folder / "d2.5.npz")
            starts = [
                d.shifted(bank["starts"][j], orig, data, bank["envelope"]) for j in task["starts"]
            ]
            fn = evaluate.physical if stage in ("oracle", "margin") else evaluate.teacher
            extra = [] if fn == evaluate.physical else [task["methods"]]
            stream = fn(meta, bank, spec, data, starts, task["horizons"], stage, *extra)
        store.save_rows(dest, stream)

    rec, ran = store.stage(root, meta, task, parents, resume, compute)
    stats = read_json(root / task["name"] / "counts.json") if stage != "scaling" else {}
    return task["name"], ran, rec["last_seconds"], stats


def session(args, meta, stage, path, *, replay=False):
    group = "pendulum-boundary-" + digest(meta)[:12]
    info = dict(meta, group=group, cell=stage, cells={stage: dict(kind="pendulum-boundary")})
    return telemetry.session(args.wandb, "pendulum", path, group, stage, info, replay=replay)


def execute_many(root, args, meta, name, pending):
    pending = list(pending)
    if not pending:
        raise ValueError(
            f"No matching {name} work. Check stage prerequisites, --cells, --anchors and --shard."
        )
    # Per-invocation log directory is independent of every immutable task.
    logdir = root / "logs"
    with lock(logdir):
        path = logdir / f"{len(list(logdir.glob('[0-9]*'))):05}-{name}"
        path.mkdir()
    write_json(path / "tasks.json", [t for t, p in pending])
    fn = partial(_work, root, meta, args.resume)
    print(f"{name} · {len(pending)} tasks · {path}", flush=True)
    with session(args, meta, name, path) as logger:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(pending)), mp_context=get_context("spawn")
        ) as pool:
            for j, (key, ran, seconds, stats) in enumerate(pool.map(fn, pending), 1):
                print(
                    f"{j}/{len(pending)} {key} {'saved' if ran else 'verified'} {seconds:.2f}s",
                    flush=True,
                )
                logger.metrics(
                    "progress", dict(tasks=j, total=len(pending), seconds=seconds, **stats)
                )


def fit(root, meta, args, D, parents):
    from rechunk.recovery import pendulum

    tag = f"d{D:g}"

    def compute(dest):
        with session(args, meta, "bc-" + tag, dest) as logger:
            if D == 3 and meta["source"]:
                src = read_json(root / "prepare/inputs.json")
                with atomic(dest / "model.pt") as p:
                    p.write_bytes((Path(meta["source"]) / "base/model.pt").read_bytes())
                    if sha256(p) != src["checkpoint"]:
                        raise ValueError("Frozen BC weights changed")
                write_json(
                    dest / "origin.json", dict(source=meta["source"], checkpoint=src["checkpoint"])
                )
            else:
                import torch

                torch.set_num_threads(1)
                data = _load(root / "prepare" / (tag + ".npz"))
                pendulum.fit(
                    meta["cfg"], data, "bc", meta["seed"], "cpu", dest, logger.callback("bc")
                )

    task = dict(name="bc/" + tag, stage="bc", D=D)
    return store.stage(root, meta, task, parents, args.resume, compute)[0]["checksum"]


def postprocess(root, meta, args, parents, stage):
    solved, ignored = store.scan(root, meta, args.from_stages)
    if ignored:
        print("Skipped unverified shards", ignored, flush=True)
    fits = {}
    tasks = []
    for name, (task, rec) in solved.items():
        spec = _spec(task)
        if not select(args, task["anchor"]) or args.cells and spec.name not in args.cells:
            continue
        deps = {name: rec["checksum"], **parents}
        if stage == "utility":
            if spec.D not in fits:
                fits[spec.D] = fit(root, meta, args, spec.D, parents)
            deps[f"bc/d{spec.D:g}"] = fits[spec.D]
        t = dict(task, stage=stage, name=stage + "/" + name, source=name)
        tasks.append((t, deps))
    execute_many(root, args, meta, stage, tasks)


def local(root, meta, args, parents, stage):
    from . import scaling

    keys = scaling.tasks(pilot=meta["profile"] == "pilot", biased=args.biased)
    if stage in ("fixture", "panel"):
        keys = [stage]
    else:
        panel = store.ready(root, meta, "scaling/panel")[1]
        parents = {**parents, "scaling/panel": panel["checksum"]}
        if args.scales and not set(args.scales) <= {k for k in keys if k.startswith("w")}:
            raise ValueError("Bad --scales key for this profile")
        k, n = args.shard
        keys = [
            key
            for j, key in enumerate(x for x in keys if x.startswith("w"))
            if j % n == k and (not args.scales or key in args.scales)
        ]
    execute_many(
        root,
        args,
        meta,
        stage,
        [(dict(name="scaling/" + key, stage="scaling", key=key), parents) for key in keys],
    )


def report(root, meta, args):
    from . import reporting

    valid, ignored = store.scan(
        root,
        meta,
        [
            "prepare",
            "scaling",
            *d.SOLVES,
            "utility",
            "oracle",
            "margin",
            "directions",
            "paths",
            "bc",
        ],
    )
    if not valid:
        raise ValueError("No verified outputs to report")
    parents = {k: r["checksum"] for k, (task, r) in valid.items()}
    snapshot = dict(parents=parents, ignored=ignored, paper=args.paper, figures=not args.no_figures)
    records = None
    if "prepare" in valid and meta["source"]:
        records = history.snapshot(Path(meta["source"]), args.comparison)
        snapshot["history"] = digest(records[0])
    tag = "reports/" + digest(snapshot)[:16]
    task = dict(name=tag, stage="report", paper=args.paper, figures=not args.no_figures)

    def compute(path):
        write_json(path / "snapshot.json", snapshot)
        with session(args, meta, "report", path) as logger:
            reporting.report(root, meta, valid, ignored, path, logger, args, records)

    store.stage(root, meta, task, parents, args.resume, compute)
    write_text(root / "LATEST", tag + "\n")
    print("Report", root / tag, flush=True)


def run(args, meta):
    from rechunk import tracking

    root = args.out.resolve()
    for p in (args.source.resolve(), args.comparison.resolve()):
        if root.is_relative_to(p) or p.is_relative_to(root):
            raise ValueError("Keep historical and new run trees separate")
    if (
        args.stages[0] in ("report", "utility", "paths", "scaling")
        and not (root / "manifest.json").is_file()
    ):
        raise ValueError(f"{args.stages[0]} requires saved inputs")
    store.init(root, meta, args.resume)
    tracking.preflight(args.wandb)
    parents = {}
    for stage in args.stages:
        if stage == "report":
            report(root, meta, args)
            continue
        if stage == "fixture":
            local(root, meta, args, {}, stage)
            continue
        if not parents:
            if (
                stage in ("paths", "utility", "scaling")
                and not (root / "prepare/DONE.json").exists()
            ):
                raise ValueError(
                    f"{stage} requires the prepared bank and completed upstream stages"
                )
            rec, _ = store.stage(
                root,
                meta,
                dict(name="prepare", stage="prepare"),
                {},
                args.resume,
                partial(d.prepare, meta),
            )
            parents["prepare"] = rec["checksum"]
            bank = read_json(root / "prepare/bank.json")
            print("Master bank", bank["bank_id"], "focus anchors", bank["focus"], flush=True)
        if stage == "prepare":
            continue
        if stage in ("utility", "paths"):
            postprocess(root, meta, args, parents, stage)
        elif stage in ("panel", "scaling"):
            local(root, meta, args, parents, stage)
        else:
            execute_many(
                root, args, meta, stage, [(t, parents) for t in jobs(meta, stage, bank, args)]
            )


def publish(args):
    """Explicit tracker replay only, reading a complete immutable figure snapshot."""
    import json

    from rechunk import tracking

    root = args.out.resolve()
    name = (root / "LATEST").read_text().strip()
    meta = read_json(root / "manifest.json")
    task, rec = store.ready(root, meta, name)
    if task["stage"] != "report":
        raise ValueError("LATEST is not a report")
    tracking.preflight(args.wandb)
    path = root / name
    with session(args, meta, "report", path, replay=True) as logger:
        if "metrics.jsonl" in rec["files"]:
            with (path / "metrics.jsonl").open() as f:
                for line in f:
                    logger.tracker.send(telemetry._send, json.loads(line))
        for filename in rec["files"]:
            item = path / filename
            if filename.startswith("motion/") and item.suffix == ".gif":
                logger.tracker.send(telemetry._media, item.stem, item, item.with_suffix(".png"))
            elif item.parent == path and item.suffix == ".png":
                logger.figure(item.stem, item)
