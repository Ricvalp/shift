"""Durable per-stage metrics and animation logs, with optional W&B mirroring."""

import math
import os
import uuid
from contextlib import contextmanager
from numbers import Real
from pathlib import Path

from .. import tracking
from ..io import encode, write_json


def _send(run, sdk, values):
    run.log(values)


def _define(run, sdk, prefix):
    run.define_metric(f"{prefix}/update")
    run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/update")


def _media(run, sdk, name, gif, png):
    run.log(
        {f"motion/{name}": sdk.Video(str(gif), format="gif"), f"frames/{name}": sdk.Image(str(png))}
    )


class Logger:
    def __init__(self, out, task, tracker=None):
        self.out = Path(out)
        self.task = task
        self.tracker = tracker

    def metrics(self, prefix, values):
        scalars = {}
        for k, v in values.items():
            if isinstance(v, Real) or getattr(v, "dtype", None) is not None and v.ndim == 0:
                x = float(v)
                if not math.isfinite(x):
                    raise FloatingPointError(f"Nonfinite {prefix}/{k}")
                scalars[f"{prefix}/{k}"] = x
        if not scalars:
            return
        with (self.out / "metrics.jsonl").open("a") as f:
            f.write(encode(scalars) + "\n")
        if self.tracker:
            self.tracker.send(_send, scalars)

    def callback(self, prefix):
        if self.tracker:
            self.tracker.send(_define, prefix)

        def log(step, metrics):
            self.metrics(prefix, dict(metrics, update=step))

        return log

    def figure(self, name, png):
        if self.tracker:
            self.tracker.send(lambda run, sdk: run.log({f"figures/{name}": sdk.Image(str(png))}))

    def movie(self, name, tracks, **kwargs):
        from .playback import render

        folder = self.out / "motion"
        folder.mkdir(exist_ok=True)
        gif, png = render(self.task, folder / name, tracks, **kwargs)
        if self.tracker:
            self.tracker.send(_media, name, gif, png)


@contextmanager
def session(mode, task, out, group, stage, config, *, replay=False):
    tracker = None
    if mode != "disabled":
        directory = Path("runs/tracking").resolve()
        if directory.is_relative_to(out.resolve()):
            raise ValueError("W&B directory and scientific output must be separate")
        directory.mkdir(parents=True, exist_ok=True)
        try:
            import wandb

            tag = config["cells"].get(stage, {"kind": "base"})
            name = task
            if task == "pushing" and "restarts" in config["cfg"]:
                name = f"pushing-shooting-{config['profile']}"
            run = wandb.init(
                project=os.environ.get("WANDB_PROJECT") or "shift",
                entity=os.environ.get("WANDB_ENTITY") or None,
                group=group,
                config={**config, **tag, "saved_replay": replay},
                mode=mode,
                dir=str(directory),
                job_type=task,
                name=config.get("run_name") or f"{name}-{stage}-s{config['seed']}",
                id=uuid.uuid4().hex,
                reinit="create_new",
                force=mode == "online",
                save_code=False,
                settings=wandb.Settings(
                    console="off",
                    disable_git=True,
                    disable_code=True,
                    symlink=False,
                    x_save_requirements=False,
                    x_disable_meta=True,
                    init_timeout=45,
                    finish_timeout=45,
                    finish_timeout_raises=True,
                ),
            )
            tracker = tracking.Tracker(run, wandb)
            print(f"W&B {mode} · {group} · {stage} · {run.id}", flush=True)
        except Exception as exc:  # noqa: BLE001 - Keep SDK failures isolated from training.
            tracking._warning("startup", exc)
            if replay:
                raise RuntimeError("Could not start saved W&B session") from None
    ok = False
    try:
        yield Logger(out, task, tracker)
        ok = True
    finally:
        if tracker:
            try:
                tracker.run.finish(exit_code=0 if ok and not tracker.failed else 1)
            except Exception as exc:  # noqa: BLE001 - Preserve local results if upload fails.
                tracker.failed = True
                tracking._warning("finish", exc)
        if not replay:
            write_json(
                out / "tracking.json",
                dict(
                    mode=mode,
                    group=group,
                    run_id=getattr(tracker.run, "id", None) if tracker else None,
                    logged=bool(tracker and ok and not tracker.failed),
                ),
            )
        elif ok and tracker.failed:
            raise RuntimeError("W&B could not finish logging saved files")


def publish(source, mode):
    """Re-log local training curves, scalar records and movies without any scientific execution."""
    import json

    from ..artifacts import receipt
    from ..io import read_json

    if mode == "disabled":
        raise ValueError("Choose offline or online for saved W&B logging")
    tracking.preflight(mode)
    record = read_json(source / "run.json")
    done = receipt(source, record["id"])
    info = {
        k: record[k]
        for k in (
            "experiment",
            "profile",
            "cell",
            "cells",
            "cfg",
            "group",
            "device",
            "seed",
            "dependencies",
            "code",
        )
    }
    if info["experiment"] not in ("pushing", "pendulum"):
        raise ValueError("Expected a recovery run")
    if "reuse" in record:
        info["reuse"] = record["reuse"]
    with session(
        mode, info["experiment"], source, info["group"], info["cell"], info, replay=True
    ) as logger:
        tracker = logger.tracker
        seen = set()
        with (source / "metrics.jsonl").open() as f:
            for line in f:
                values = json.loads(line)
                for key in values:
                    if key.endswith("/update") and key not in seen:
                        tracker.send(_define, key.rsplit("/", 1)[0])
                        seen.add(key)
                tracker.send(_send, values)
        for path in done["files"]:
            if path.startswith("motion/") and path.endswith(".gif"):
                movie = source / path
                tracker.send(_media, movie.stem, movie, movie.with_suffix(".png"))
        if "recovery.png" in done["files"]:
            logger.figure("recovery", source / "recovery.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Publish completed recovery cells to W&B")
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--wandb", choices=["online", "offline"], required=True)
    args = parser.parse_args()
    for source in args.sources:
        publish(source, args.wandb)
