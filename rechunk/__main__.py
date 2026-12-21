"""The default entry point parses arguments only. Scientific imports are stage-local."""

import argparse
import importlib
from contextlib import nullcontext
from pathlib import Path

from . import design, doctor, pusht, scheduler, tracking
from .artifacts import receipt, transaction
from .figure_style import export_mode
from .io import ROOT, code_id, digest, read_json, versions, write_json


def local(a):
    parent = {}
    if a.command == "reference":
        name = a.name
        cfg = read_json(a.config or ROOT / "configs" / f"{name}.json")
        if name == "arm":
            if a.strict:
                raise ValueError("Arm refinement is configured in arm.json")
            cfg["mode"] = a.mode
        else:
            if a.mode != "main":
                raise ValueError("Supplements apply only to arm")
            if a.strict:
                cfg["strict"] = True
    else:
        source = read_json(a.source / "run.json")
        name, cfg = source["experiment"], source["cfg"]
        if source["operation"] != "reference":
            raise ValueError("Expected saved reference stage")
        parent = {source["id"]: receipt(a.source, source["id"])["checksum"]}
    meta = dict(
        experiment=name,
        cfg=cfg,
        operation=a.command,
        code=code_id(),
        dependencies=versions(),
        device="cpu",
        precision="float64",
    )
    if a.command == "plot":
        meta["paper"] = a.paper
    ident = digest([meta, parent])
    package = importlib.import_module("rechunk." + name)
    mode = export_mode(a.paper) if a.command == "plot" else nullcontext()
    with mode, transaction(a.out, ident, meta, parent, a.resume):
        if a.command == "plot":
            package.plot(a.source, a.out)
        else:
            package.run(cfg, a.out)
    print("Completed", name, ident, a.out)


def prepare(a):
    cfg = design.resolve(a.profile, read_json(a.override) if a.override else {})
    if a.seeds:
        cfg["seeds"] = a.seeds
    if a.refs is not None:
        cfg["refs"] = a.refs
    if a.strict:
        cfg["strict"] = True
    if a.equal_count:
        cfg["equal_count"] = True
    selection = (
        design.preview_selection(cfg)
        if getattr(a, "software", False)
        else pusht.load_selection(a.data)
    )
    m = design.check(design.graph(a.profile, cfg, selection, a.device, cpu_eval=a.cpu_eval))
    if a.manifest is None:
        a.manifest = Path("plans") / (a.profile + ".json")
    if a.command == "freeze":
        if a.manifest.exists():
            if read_json(a.manifest) != m:
                raise FileExistsError("Choose a new immutable manifest path")
        else:
            write_json(a.manifest, m)
        print("Frozen", a.manifest)
    scheduler.plan(m, a)


def recorded(a):
    m = design.check(read_json(a.manifest))
    if getattr(a, "expected_manifest", None) and m["manifest"] != a.expected_manifest:
        raise ValueError("Manifest changed since submission")
    if a.command == "submit":
        scheduler.submit(m, a)
    elif a.command == "status":
        scheduler.report(m, a)
    elif a.command == "run":
        from .runner import execute

        execute(m, a)
    elif a.command == "log-saved":
        from .study.saved_tracking import publish

        publish(m, a.source, tracking.mode(a), figures=a.wandb_figures)
    elif a.command == "aggregate":
        from .study.report import aggregate

        selected = tracking.mode(a)
        if a.wandb_figures and selected == "disabled":
            raise ValueError("--wandb-figures requires W&B offline or online mode")
        tracking.preflight(selected)
        aggregate(m, a.root, a.out, a.through, a.resume, paper=a.paper)
        with tracking.session(selected, m, a.out, through=a.through) as tracker:
            if tracker:
                from .study.report_tracking import log_report

                tracker.send(log_report, a.out, through=a.through, figures=a.wandb_figures)


def _paper_option(parser):
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Use LaTeX fonts and verify embedded Type 1 fonts in each PDF with pdffonts",
    )


def parser():
    from .recovery.cli import add_parser as add_recovery

    p = argparse.ArgumentParser(prog="python -m rechunk")
    actions = p.add_subparsers(dest="command", required=True)
    doctor.arguments(actions.add_parser("doctor", help="Check installed versions offline"))
    for name in ("reference", "plot"):
        a = actions.add_parser(name)
        a.set_defaults(func=local)
        a.add_argument("--out", type=Path, required=True)
        a.add_argument("--resume", action="store_true")
        if name == "reference":
            a.add_argument("name", choices=["arm", "planar"])
            a.add_argument("--mode", choices=["main", "waypoint", "scalar"], default="main")
            a.add_argument("--config", type=Path)
            a.add_argument("--strict", action="store_true")
        else:
            a.add_argument("source", type=Path)
            _paper_option(a)
    pusht.add_parser(actions)
    add_recovery(actions)
    for name in ("plan", "freeze", "status", "submit", "run", "aggregate", "log-saved"):
        a = actions.add_parser(name)
        if name != "log-saved":
            a.add_argument("--root", type=Path, default=Path("runs/push"))
        if name in ("plan", "freeze", "run", "submit"):
            a.add_argument("--data", type=Path, default=Path("data/pusht"))
        if name in ("plan", "freeze", "submit"):
            a.add_argument("--partition", choices=list(scheduler.DEVICES), default="aiq")
            a.add_argument("--resources", type=Path, default=ROOT / "configs/resources.json")
            a.add_argument("--cap", type=int, default=4)
        if name in ("plan", "freeze"):
            a.set_defaults(func=prepare)
            a.add_argument("--profile", choices=["pilot", "full"], default="pilot")
            a.add_argument("--override", type=Path, help="JSON overrides, top-level keys only")
            a.add_argument("--manifest", type=Path)
            a.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
            a.add_argument("--refs", type=int)
            a.add_argument("--seeds", type=int, nargs="+")
            a.add_argument("--strict", action="store_true")
            a.add_argument("--equal-count", action="store_true")
            a.add_argument(
                "--cpu-eval",
                action="store_true",
                help="Plan local evaluation with the pinned CPU wheel",
            )
            if name == "plan":
                a.add_argument("--software", action="store_true", help="Unbound offline preview")
        else:
            a.set_defaults(func=recorded)
            a.add_argument("manifest", type=Path)
        if name in ("submit", "run", "aggregate"):
            a.add_argument("--resume", action="store_true")
        if name in ("submit", "run", "aggregate", "log-saved"):
            a.add_argument(
                "--wandb",
                choices=tracking.MODES,
                help="Track training or a report. Defaults to RECHUNK_WANDB or disabled.",
            )
        if name == "run":
            a.add_argument("stage", choices=design.STAGES)
            a.add_argument("--expected-manifest")
            g = a.add_mutually_exclusive_group(required=True)
            g.add_argument("--index", type=int)
            g.add_argument("--all", action="store_true")
        if name == "status":
            a.add_argument("--all", action="store_true")
            g = a.add_mutually_exclusive_group()
            g.add_argument("--verify", action="store_true", help="Hash all outputs")
            g.add_argument("--small", action="store_true", help="Verify results-only transfer")
        if name == "submit":
            a.add_argument("stage", choices=(*design.STAGES, *design.GROUPS))
            a.add_argument("--full", action="store_true")
            a.add_argument("--indices", type=int, nargs="+")
        if name == "log-saved":
            a.add_argument(
                "source", type=Path, help="Completed wm/base/post or aggregate directory"
            )
        if name in ("aggregate", "log-saved"):
            a.add_argument(
                "--wandb-figures",
                action="store_true",
                help="Include selected saved PNGs in the W&B report",
            )
        if name == "aggregate":
            a.add_argument("--through", choices=("physical", "labels", "eval"), default="eval")
            a.add_argument("--out", type=Path, required=True)
            _paper_option(a)
    return p


def main():
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
