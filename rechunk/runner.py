"""A single row implementation for interactive CPU runs and scheduled workers."""

import os
from .artifacts import receipt, transaction, statuses
from .design import lookup
from .io import code_id, versions, seed


def execute(m, args):
    stage = args.stage
    rows = m["rows"][stage]
    if args.index is None and not args.all:
        raise ValueError("Specify --index N or --all")
    if args.index is not None and not 0 <= args.index < len(rows):
        raise IndexError(args.index)
    deps = m["eval_dependencies"] if stage == "eval" else m["dependencies"]
    if m["code"] != code_id() or deps != versions():
        raise ValueError("Code or dependencies changed. Recreate the frozen environment.")
    if m["data"] == "UNBOUND":
        raise ValueError("An offline preview is not an experiment")
    from .pusht import Data

    ds = Data(args.data)
    if m["data"] != ds.fingerprint:
        raise ValueError("Changed data or split")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    by_id = lookup(m)
    selected = rows if args.all else [rows[args.index]]
    needed = set()
    todo = [r["id"] for r in selected]
    while todo:
        key = todo.pop()
        if key not in needed:
            needed.add(key)
            todo.extend(by_id[key]["parents"])
    states = statuses(m, args.root, needed=needed)
    for r in selected:
        path = args.root / r["id"]
        if states[r["id"]] == "ok":
            receipt(path, r["id"])
            print("Already completed", path)
            continue
        if any(states[p] != "ok" for p in r["parents"]):
            raise ValueError(f"Incomplete or stale parents of {r['id']}")
        parents = {}
        folders = {}
        for p in r["parents"]:
            folder = args.root / p
            parents[p] = receipt(folder, p)["checksum"]
            folders.setdefault(by_id[p]["stage"], []).append(folder)
        meta = {k: v for k, v in m.items() if k not in ("rows", "evaluation")}
        meta.update(task=r, precision="float32 training/inference, float64 teacher and simulator")
        with transaction(path, r["id"], meta, parents, args.resume):
            dispatch(m, r, path, folders, ds)
        print("Completed", stage, r["index"], path)


def dispatch(m, r, out, parents, ds):
    import torch
    from .study.training import train, setup
    from .io import write_json

    cfg, device = m["cfg"], m["eval_device"] if r["stage"] == "eval" else m["device"]
    stage, ref = r["stage"], r["ref"]
    key = seed("phase1", stage, r["seed"], ref)
    setup(device, key)
    write_json(
        out / "hardware.json",
        dict(
            key=key,
            device=device,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        ),
    )

    def get(name):
        return parents[name][0]

    if stage == "wm":
        from .study.calibration import world

        return world(cfg, out, key, device, ds)
    ep = ds.reference(ref)
    if stage == "base":
        train(cfg, out, key, device, [ep])
    elif stage == "bank":
        from .study.bank import bank

        bank(cfg, out, key, device, ep, get("base"), get("wm"))
    elif stage in ("screen", "labels"):
        from .study.teachers import generate

        generate(cfg, out, device, ep, get("wm"), get("bank"), r["span"], stage == "screen")
    elif stage == "physical":
        from .study.physical import physical

        physical(cfg, out, ep, get("bank"), get("screen"))
    elif stage == "post":
        from .study.post import post

        post(cfg, out, key, device, ep, get("base"), parents["screen"] + parents.get("labels", []))
    elif stage == "eval":
        from .study.evaluate import evaluate

        schedule = m["evaluation"][str(ref)][slice(*r["span"])]
        evaluate(cfg, out, key, device, ep, get("base"), get("post"), schedule)
    else:
        raise ValueError(stage)
