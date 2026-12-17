"""Optional W&B sessions. Only explicitly enabled training and report commands enter here."""

from __future__ import annotations

import os
import sys
import uuid
from contextlib import contextmanager
from copy import deepcopy
from importlib import metadata
from pathlib import Path

from .io import ROOT, read_json

STAGES = ("wm", "base", "post")
MODES = ("disabled", "offline", "online")


def mode(args):
    value = getattr(args, "wandb", None) or os.environ.get("RECHUNK_WANDB", "disabled")
    if value not in MODES:
        raise ValueError(f"RECHUNK_WANDB must be one of {MODES}")
    return value


def check_install():
    """Check packaging metadata only, even on a login node."""
    pin = (ROOT / "requirements-wandb.txt").read_text().strip()
    try:
        version = metadata.version("wandb")
    except metadata.PackageNotFoundError:
        version = None
    if pin != f"wandb=={version}":
        raise ValueError(
            f"Tracking requires {pin}. Run python -m pip install -r requirements-wandb.txt"
        )
    return version


def preflight(selected):
    if selected == "disabled":
        return
    if selected not in MODES:
        raise ValueError("Invalid W&B mode")
    if selected == "online" and os.environ.get("WANDB_MODE", "online") != "online":
        raise ValueError("WANDB_MODE conflicts with the requested online run")
    if any(os.environ.get(k) for k in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_SWEEP_ID")):
        raise ValueError("Unset WANDB_RUN_ID, WANDB_RESUME and WANDB_SWEEP_ID for independent rows")
    check_install()


def _warning(action, exc):
    # SDK exceptions can contain credentials, request bodies or URLs.
    print(
        f"WARNING: W&B {action} failed ({type(exc).__name__}). "
        "Check the tracking logs. Local artifacts remain authoritative.",
        file=sys.stderr,
        flush=True,
    )


class Tracker:
    """Isolate a telemetry outage from the local training and checkpoint path."""

    def __init__(self, run, sdk):
        self.run = run
        self.sdk = sdk
        self.failed = False

    def send(self, callback, *args, **kwargs):
        if self.failed:
            return
        try:
            callback(self.run, self.sdk, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - SDK failure cannot invalidate a training row.
            self.failed = True
            _warning(callback.__name__, exc)


def _start(selected, m, out, task, through, replay):
    import wandb

    # Mutable SDK files must stay outside the hashed scientific output tree.
    directory = Path("runs/tracking").resolve()
    if directory.is_relative_to(out.resolve()):
        raise ValueError("Choose an output directory separate from runs/tracking")
    directory.mkdir(parents=True, exist_ok=True)
    record = read_json(out / "run.json")
    config = {
        k: m[k]
        for k in (
            "manifest",
            "profile",
            "code",
            "data",
            "condition",
            "dependencies",
            "device",
            "N_policy",
            "N_WM",
            "cfg",
            "refs",
            "eval_device",
            "eval_dependencies",
        )
    }
    config.update(
        run_id=record["run_id"],
        simulator="ReCHUNK local Push-T (Pymunk)",
        tracking_mode=selected,
        tracking_version=wandb.__version__,
        saved_replay=replay,
    )
    if task is None:
        stage = f"report-{through}"
        label = stage
        config.update(
            through=through,
            report_code=record["code"],
            paper=record["paper"],
            report_dependencies=record["dependencies"],
        )
    else:
        stage = task["stage"]
        label = f"{stage}-s{task['seed']}"
        if task["ref"] is not None:
            label += f"-r{task['ref']}"
        config.update(
            task=task,
            seed=task["seed"],
            ref=task["ref"],
            parents=record["parents"],
            precision=record["precision"],
        )
    # A retry starts a fresh stream in either mode, even after a hard kill.
    # Training restores the actual history from the checkpoint, never from W&B.
    attempt = uuid.uuid4().hex
    group = f"{m['profile']}-{m['manifest'][:12]}"
    run = wandb.init(
        mode=selected,
        project=os.environ.get("WANDB_PROJECT") or "rechunk",
        entity=os.environ.get("WANDB_ENTITY") or None,
        dir=str(directory),
        id=attempt,
        group=group,
        name=f"{group}-{label}-{attempt[:6]}",
        job_type=stage,
        config=deepcopy(config),
        reinit="create_new",
        force=selected == "online",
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
    print(f"W&B {selected} {group} {label} id={attempt}", flush=True)
    return Tracker(run, wandb)


@contextmanager
def session(selected, m, out, *, task=None, through=None, replay=False):
    """Call after preflight and after run.json exists. Never hide a scientific error."""
    if selected == "disabled" or (task is not None and task["stage"] not in STAGES):
        yield None
        return
    try:
        tracker = _start(selected, m, out, task, through, replay)
    except Exception as exc:  # noqa: BLE001 - SDK imports, login and initialization can all fail.
        _warning("initialization", exc)
        if replay:
            raise RuntimeError("W&B could not start the saved run") from None
        yield None
        return
    success = False
    try:
        yield tracker
        if replay and tracker.failed:
            raise RuntimeError("W&B could not log the saved run")
        success = not tracker.failed
    finally:
        try:
            tracker.run.finish(exit_code=0 if success else 1)
        except Exception as exc:  # noqa: BLE001 - Preserve the original training exception.
            _warning("finish", exc)
            if replay and success:
                raise RuntimeError("W&B could not finish the saved run") from None
