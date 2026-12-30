"""Opt-in addendum for experiment 1A. See docs/pendulum_boundary.md."""

import argparse
import json
import math
import os
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"

from rechunk.io import encode, read_json
from rechunk.tracking import MODES

from . import design as d
from . import history, runner, store


def split(value):
    k, n = map(int, value.split("/"))
    if not 0 <= k < n:
        raise argparse.ArgumentTypeError("Use i/n, with 0 <= i < n")
    return k, n


def parse(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("stages", nargs="+", choices=d.STAGES)
    p.add_argument(
        "--out", type=Path, help="New study root. Use a separate root for each profile and seed"
    )
    p.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    p.add_argument("--source", type=Path, default=Path("runs/pendulum-full"))
    p.add_argument("--comparison", type=Path, default=Path("runs/pendulum-torque4"))
    p.add_argument("--data-seed", type=int, default=3321)
    p.add_argument(
        "--reconstruct",
        action="store_true",
        help="Recollect D=3 instead of importing historical inputs",
    )
    p.add_argument("--policy-limit", type=float, default=3.0)
    p.add_argument("--budget", type=int, default=256, help="Oracle subdivision budget per search")
    p.add_argument(
        "--plan", action="store_true", help="Print the design and maximum sizes without writing"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--anchors", nargs="+", type=int, help="Filter by zero-based master anchor")
    p.add_argument(
        "--shard", type=split, default=(0, 1), help="Anchor modulo i/n or scaling key modulo i/n"
    )
    p.add_argument(
        "--start",
        type=int,
        help="One master start, in a new debug directory, or inspect a saved start",
    )
    p.add_argument("--cells", nargs="+", choices=d.CELLS)
    p.add_argument(
        "--expanded", action="store_true", help="Include the other physical cells in methods"
    )
    p.add_argument(
        "--from-stages",
        nargs="+",
        choices=d.SOLVES,
        default=list(d.SOLVES),
        help="Inputs to paths or utility",
    )
    p.add_argument("--scales", nargs="+", help="Scaling task keys from the plan")
    p.add_argument("--biased", action="store_true", help="Add biased-law scaling keys")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wandb", choices=MODES, default="disabled")
    p.add_argument("--no-figures", action="store_true", help="Tables only when reporting")
    p.add_argument("--paper", action="store_true", help="Typeset figures with system LaTeX")
    p.add_argument("--method", help="Inspect filter")
    p.add_argument("--horizon", type=int, choices=d.HORIZONS, help="Inspect filter")
    p.add_argument("--trace", action="store_true", help="Inspect full records, including controls")
    a = p.parse_args(argv)
    if (
        a.workers < 1
        or a.budget < 0
        or a.data_seed < 0
        or not math.isfinite(a.policy_limit)
        or a.policy_limit <= 0
    ):
        p.error("Expected positive workers, P and nonnegative budget and seed")
    if (
        a.start is not None
        and not 0 <= a.start < 400
        or a.anchors
        and not set(a.anchors) <= set(range(50))
    ):
        p.error("Master start must be 0..399, anchors 0..49")
    if (
        len(set(a.stages)) != len(a.stages)
        or len(a.stages) > 1
        and {"audit", "inspect", "publish"} & set(a.stages)
    ):
        p.error("Run audit, publish and inspect individually and avoid duplicate stages")
    if a.stages != ["audit"] and not a.out and not a.plan:
        p.error("Specify --out for this study")
    if a.stages == ["publish"] and a.wandb == "disabled" and not a.plan:
        p.error("Publishing requires explicit --wandb online or --wandb offline")
    if a.stages == ["inspect"] and a.start is None:
        p.error("Choose --start for inspect")
    if a.stages != ["inspect"] and (a.method or a.horizon or a.trace):
        p.error("--method, --horizon and --trace apply to inspect only")
    if a.data_seed != 3321:
        a.reconstruct = True
    return a


def preview(args, meta):
    pilot = meta["profile"] == "pilot"
    selected = sum(runner.select(args, i) for i in range(50))
    active = min(selected, 1 if args.start is not None else 2 if pilot else 50)
    focused = min(4, active)
    per = 1 if args.start is not None else 2 if pilot else 8
    costs = {}
    for stage in args.stages:
        if stage in ("fixture", "panel", "scaling"):
            from . import scaling

            keys = scaling.tasks(pilot=pilot, biased=args.biased)
            costs[stage] = dict(
                keys=(
                    [stage]
                    if stage != "scaling"
                    else [
                        x
                        for x in keys
                        if x.startswith("w") and (not args.scales or x in args.scales)
                    ]
                ),
                complete_scaling_estimate=scaling.estimate(pilot=pilot, biased=args.biased),
            )
        elif stage in ("paths", "utility"):
            costs[stage] = dict(
                verified_inputs_only=args.from_stages,
                additional_fits_at_most=(1 + int(args.reconstruct)) if stage == "utility" else 0,
                cost="one BC continuation per legal proposal plus baseline per start/shard"
                if stage == "utility"
                else "up to two physical searches per failed continuation",
            )
        elif stage in ("audit", "inspect", "prepare", "report", "publish"):
            costs[stage] = dict(teacher_solves=0)
        else:
            group = []
            for spec in d.cells(stage, args.cells, args.expanded):
                n = focused if stage in ("margin", "mismatch", "sensitivity") else active
                hs = d.FOCUS if stage in ("mismatch", "sensitivity") else meta["horizons"]
                if stage == "directions":
                    hs = [h for h in hs if h > 1]
                methods = d.methods(stage, spec, True)
                pairs = n * per * len(hs)
                extra = meta["cfg"]["restarts"] - 1 if "shooting" in methods else 0
                shared = n * len(hs) if "shared" in methods else 0
                count = (len(methods) + extra) * pairs - (
                    (n - focused) * per * len(hs) if "shared_direct" in methods else 0
                )
                group.append(
                    dict(
                        cell=spec.tag,
                        methods=methods,
                        horizons=hs,
                        starts=n * per,
                        pairs=pairs,
                        proposals_with_restarts=count,
                        references=shared,
                        searches=pairs * ({"oracle": 1, "margin": 12}.get(stage, 0)),
                        max_continuation_and_direct_calls=(
                            len(set(methods) - {"unchanged", "shooting"})
                            + int("combined" in methods)
                        )
                        * pairs,
                    )
                )
            costs[stage] = group
    return dict(
        manifest=meta,
        estimates=costs,
        note="Upper sizes before inspecting saved bank, pilot strata and completed shards. No jobs launched.",
    )


def inspect(a):
    meta = read_json(a.out / "manifest.json")
    valid, ignored = store.scan(
        a.out, meta, [*d.SOLVES, "oracle", "paths", "directions", "utility", "margin"]
    )
    for name, (task, _) in valid.items():
        if a.start not in task["starts"] or a.cells and runner._spec(task).name not in a.cells:
            continue
        for r in store.records(a.out / name):
            if r.get("start", a.start) != a.start or a.horizon and r["horizon"] != a.horizon:
                continue
            if a.method and r.get("method", a.method) != a.method:
                continue
            fields = (
                r if a.trace else {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
            )
            if not a.trace and "result" in r:
                fields.update(
                    {k: v for k, v in r["result"].items() if not isinstance(v, (list, dict))}
                )
            print(encode(dict(shard=name, record=fields)))
    if ignored:
        print(encode(dict(ignored=ignored)))


def main(argv=None):
    a = parse(argv)
    if a.plan:
        print(json.dumps(preview(a, d.manifest(a)), indent=2))
    elif a.stages == ["audit"]:
        print(json.dumps(history.audit(a.source, a.comparison), indent=2, sort_keys=True))
    elif a.stages == ["inspect"]:
        inspect(a)
    elif a.stages == ["publish"]:
        runner.publish(a)
    else:
        runner.run(a, d.manifest(a))


if __name__ == "__main__":
    main()
