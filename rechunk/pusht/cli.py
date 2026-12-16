"""CLI design and manifest inspection. No NumPy, Zarr or Pymunk import at startup."""

import argparse
import json
from pathlib import Path

from rechunk.io import ROOT

from .manifest import CONDITIONS, audited, dataset, load_selection


def add_parser(subparsers):
    data = subparsers.add_parser("data", help="Stage, audit, select or verify Push-T")
    actions = data.add_subparsers(dest="data_action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=Path("data/pusht"))
    common.set_defaults(func=dispatch)

    prepare = actions.add_parser("prepare", parents=[common], help="Import and split by episode")
    group = prepare.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--download", action="store_true", help="Fetch the configured archive over HTTPS"
    )
    group.add_argument(
        "--source", type=Path, help="Local ZIP or directory containing the v7 Zarr export"
    )
    prepare.add_argument("--config", type=Path, default=ROOT / "configs" / "data.json")
    prepare.add_argument(
        "--sha256", type=str.lower, help="Trusted digest of the archive or local array tree"
    )
    actions.add_parser(
        "inspect", parents=[common], help="Summarize hashes, format and split without simulation"
    )
    actions.add_parser("verify", parents=[common], help="Verify checksums and frozen cohort")
    audit = actions.add_parser(
        "audit", parents=[common], help="Replay and certify reference candidates"
    )
    select = actions.add_parser(
        "select", parents=[common], help="Freeze eligible training references"
    )
    for parser in (audit, select):
        parser.add_argument(
            "--condition",
            choices=CONDITIONS,
            default="public",
            help="native explicitly changes the policy demonstration to a new simulator recording",
        )
    select.add_argument("--count", type=int, required=True, choices=range(1, 11))
    select.add_argument(
        "--exclude-development", type=int, action="append", default=[], metavar="ID"
    )


def describe(ds):
    d = ds["identity"]
    return dict(
        fingerprint=ds["fingerprint"],
        source=d["source"],
        sha256=d["source_sha256"],
        export=d["cfg"]["export"],
        episodes=len(d["episode_ends"]),
        rows=d["episode_ends"][-1],
        counts=dict(N_policy=1, N_WM=d["N_WM"], validation=len(d["val"])),
        data_types=[d["obs_dtype"], d["action_dtype"]],
        contact=d["contact_source"],
        timing=d["timing"],
        split=d["split"],
        split_seed=d["cfg"]["split_seed"],
        train=d["train"],
        val=d["val"],
    )


def dispatch(args):
    if args.data_action == "inspect":
        result = describe(dataset(args.root))
    elif args.data_action == "verify":
        result = load_selection(args.root)
        audited(args.root, dataset(args.root), result["condition"])
        result = dict(verified=True, **result)
    else:
        import fcntl

        args.root.mkdir(parents=True, exist_ok=True)
        with (args.root / ".staging.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.data_action == "prepare":
                from .staging import prepare

                result = describe(prepare(args))
            elif args.data_action == "audit":
                from .audit import audit

                result = {
                    k: v for k, v in audit(args).items() if k not in {"identity", "training_order"}
                }
            elif args.data_action == "select":
                from .audit import select

                result = select(args)
            else:
                raise ValueError("Unknown data command")
    print(json.dumps(result, indent=2))
