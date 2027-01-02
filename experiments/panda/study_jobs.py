"""One frozen parent and immutable banks shared by all post-training arms."""

import os
import subprocess
import sys
from itertools import groupby

import numpy as np
import torch

from rechunk.io import atomic, read_json, seed, sha256, write_json

from . import panda
from . import study_policy as policy
from .study_data import EVAL, K, handoffs, native, reference
from .study_protocol import POOLS


def examples(ref, bank, name):
    if name in ("frozen", "continued"):
        return [], None
    required = POOLS[name]
    rows = [r for r in bank if all(r["results"][key]["ok"] for key in required)]
    if not rows:
        return [], None
    clean_obs, clean_cmd = policy.windows(ref)
    ids, obs, commands = [], [], []
    for row in rows:
        q = row["q"]
        ids.append(row["id"])
        obs.append(clean_obs[q] if name == "duplicate" else row["obs"])
        commands.append(
            clean_cmd[q] if name in ("copy", "duplicate") else row["results"][required[0]]["u"]
        )
    return ids, (np.stack(obs), np.stack(commands))


def checkpoint(out, cfg, net, loss, fit, name, parent=None):
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise FloatingPointError("Nonfinite policy weights")
    with atomic(out / "policy.pt") as p:
        torch.save(
            dict(
                weights=weights,
                run_id=cfg["run_id"],
                inputs=cfg["inputs"],
                fit=fit,
                policy=name,
                updates=len(loss),
                parent=parent,
            ),
            p,
        )
    np.save(out / "loss.npy", loss)


def base(m, ref, fit, cfg, out, log):
    from .study_collection import prepare

    net, loss = policy.train(
        ref, None, fit, cfg["base_steps"], cfg["device"], log.callback("training")
    )
    checkpoint(out, cfg, net, loss, fit, "base")
    bank = prepare(m, ref, fit, net, cfg)
    starts = list(handoffs(m, ref, net, fit, cfg))
    write_json(out / "proposals.json", bank)
    write_json(out / "handoffs.json", starts)
    log.metrics("bank", dict(proposals=len(bank), handoffs=len(starts)))
    for phase in EVAL:
        shifts = [
            np.linalg.norm(r["shift_mm"][:2])
            for r in starts
            if r["phase"] == phase and r["kind"] == "controlled"
        ]
        log.metrics(f"handoffs/{phase}", dict(mean_xy_mm=np.mean(shifts), max_xy_mm=max(shifts)))


def movie(m, ref, starts, paths, out, log):
    # Preselected positive x disturbance, zero y, first draw, including prefix.
    max_x = max(s["dx_mm"] for s in starts if s["kind"] == "controlled")
    i = next(
        i
        for i, r in enumerate(starts)
        if r["kind"] == "controlled" and r["dx_mm"] == max_x and r["dy_mm"] == 0 and r["draw"] == 0
    )
    r = starts[i]
    t = r["q"] - K
    d = native(m, ref, t)
    poses = list(ref["qpos"][:t])
    for u in r["prefix"]:
        poses.append(d.qpos.copy())
        policy.native_step(m, d, u)
    np.testing.assert_array_equal(d.qpos, paths["qpos"][i, 0])
    poses.extend(paths["qpos"][i])
    gif = out / "closure.gif"
    replay = out / "closure.npz"
    np.savez_compressed(replay, qpos=np.asarray(poses)[None], target=ref["target"][None])
    # Isolate native GL drivers from the policy process. A node without EGL
    # should retain every evaluation and an explicit, replayable media failure.
    gif.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-B",
        "-m",
        "experiments.panda.playback",
        str(replay),
        "--out",
        str(gif),
    ]
    backend = os.getenv("PANDA_GL", "egl")
    render = subprocess.run(command, env=dict(os.environ, MUJOCO_GL=backend), check=False)
    ok = render.returncode == 0 and gif.is_file()
    write_json(
        out / "movie.json",
        dict(
            trial=r["id"], handoff=r["q"], rendered=ok, backend=backend, exit_code=render.returncode
        ),
    )
    log.metrics("motion", dict(rendered=ok))
    if not ok:
        print(f"WARNING: rendering failed. Replay the saved poses in {replay}", flush=True)
    elif log.tracker:
        log.tracker.send(
            lambda run, sdk: run.log({"motion/closure": sdk.Video(str(gif), format="gif")})
        )


def student(root, m, ref, fit, name, cfg, out, log):
    folder = root / f"base/s{fit}"
    parent = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    if parent["fit"] != fit or parent["run_id"] != cfg["run_id"] or parent["policy"] != "base":
        raise ValueError("Wrong Panda parent")
    net = policy.load(ref, parent["weights"], cfg["device"])
    ids, extra = examples(ref, read_json(root / f"collection/s{fit}.json"), name)
    cohort = dict(ids=ids, fallback=extra is None and name not in ("frozen", "continued"))
    write_json(out / "cohort.json", cohort)
    log.metrics("pool", dict(size=len(ids), fallback=cohort["fallback"]))
    if extra is not None:
        np.savez_compressed(out / "added.npz", obs=extra[0], actions=extra[1])
    loss = np.empty(0)
    if name != "frozen":
        net, loss = policy.train(
            ref, extra, fit, cfg["post_steps"], cfg["device"], log.callback("training"), parent=net
        )
    checkpoint(out, cfg, net, loss, fit, name, sha256(folder / "policy.pt"))
    trials = []
    for q, group in groupby(read_json(folder / "handoffs.json"), key=lambda r: r["q"]):
        starts = list(group)
        snapshots = [dict(q=q, **r["state"]) for r in starts]
        paths, results = policy.evaluate(m, ref, net, snapshots, seed("panda-eval-noise", fit))
        np.savez_compressed(out / f"paths-{q}.npz", **paths)
        for start, row in zip(starts, results, strict=True):
            trials.append(
                {**{k: v for k, v in start.items() if k not in ("prefix", "state")}, **row}
            )
        if q == EVAL["closure"] + K and cfg["video"]:
            movie(m, ref, starts, paths, out, log)
    write_json(out / "trials.json", trials)
    for kind in ("controlled", "natural", "reset"):
        subset = [r for r in trials if r["kind"] == kind]
        log.metrics(f"native/{kind}", {k: np.mean([r[k] for r in subset]) for k in results[0]})


def dispatch(root, cfg, task, out, log):
    stage = task["stage"]
    if stage == "report":
        from .study_report import report

        return report(root, cfg, out, log)
    if stage == "collection":
        from .study_collection import collect

        return collect(root, cfg, out, log)
    m, ref = panda.model(), reference()
    if stage == "base":
        return base(m, ref, task["fit"], cfg, out, log)
    if stage == "student":
        return student(root, m, ref, task["fit"], task["policy"], cfg, out, log)
    from .mjx_backend import Dynamics

    dyn = Dynamics(m, native(m, ref, 0))
    if stage == "audit":
        from .study_audit import audit

        return audit(m, ref, dyn, cfg, out, log)
    if stage == "teacher":
        from .study_collection import generate

        return generate(root, cfg, task, out, log, m, ref, dyn)
    raise ValueError(stage)
