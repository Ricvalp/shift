"""Held-out matched handoffs. Simulator restoration always means replay from reset."""

import gzip
from functools import partial
import numpy as np
from ..artifacts import Journal
from ..io import atomic, digest, encode, read_json, write_json
from ..pusht import branch, Sim
from .coordinates import errors
from .models import frozen, sample


def stream(*parts):
    return int(digest(parts)[:15], 16)


def frame(ep, t):
    v = ep.replay_obs[t + 4, :2] - ep.replay_obs[t, :2]
    slow = np.linalg.norm(v) < 1.0
    e = np.array([1.0, 0.0]) if slow else v / np.linalg.norm(v)
    return np.array([e, [-e[1], e[0]]]), bool(slow)


def handoff(ep, case, cfg, net, scale):
    t = case["t"]
    if t is None:
        return dict(outcome="missing_phase")
    sim = branch(ep, t)
    kind = case["kind"]
    info = {}
    if kind == "nominal":
        requested = np.empty((0, 2))
    elif kind == "controlled":
        basis, slow = frame(ep, t)
        offset = cfg["radius"] * np.array(case["offset"]) @ basis
        requested = ep.actions[t : t + 4] + np.outer(cfg["profiles"][cfg["pulse"]], offset)
        info.update(frame=basis, stationary=slow, requested_offset_px=offset)
    elif kind == "natural":
        key = stream("held-out prefix", case["id"])
        requested = sample(net, scale, [sim.history], [key], cfg["heun"])[0, :4]
        info.update(prefix_noise=key)
    else:
        raise ValueError(kind)
    actual = np.clip(requested, *cfg["bounds"])
    trace = []
    for u in actual:
        if sim.done:
            break
        sim.step(u)
        trace.append(sim.state())
    n = len(trace)
    ref = ep.physical_history(sim.t) if sim.t else ep.history(0)
    drift = errors(sim.history, ref, scale)
    return dict(
        info,
        state=sim.state(),
        checkpoint=sim.checkpoint(),
        prefix=trace,
        requested=requested,
        applied=actual[:n],
        saturated=requested[:n] != actual[:n],
        attained_target_offsets=actual[:n] - ep.actions[t : t + n],
        position_error_px=sim.history[5:7] - ref[5:7],
        velocity_error_px_s=((sim.history[5:7] - sim.history[:2]) - (ref[5:7] - ref[:2]))
        / cfg["dt"],
        handoff_error=drift,
        episode_budget=cfg["episode_steps"] - sim.t,
        outcome="prefix_success" if sim.done else "transferred",
    )


def finish(sim, trace, info, drift, dt):
    data = [info["state"], *trace]
    coverage = np.array([s["coverage"] for s in data])
    successful = np.flatnonzero(coverage >= 0.95)
    return dict(
        outcome="transferred",
        task_success=bool(len(successful)) or any(x["coverage"] >= 0.95 for x in info["prefix"]),
        recovery=bool(len(successful)),
        conditional=bool(len(successful)),
        peak=max(coverage),
        native_peak=max(s["reward"] for s in data),
        native_success=sim.done,
        terminated=sim.done,
        truncated=not sim.done,
        recovery_s=float(successful[0] * dt) if len(successful) else None,
        matched_drift_px=float(np.mean(drift)) if drift else None,
        final_t=sim.t,
    )


def early(info):
    if info["outcome"] == "missing_phase":
        return dict(
            outcome="missing_phase",
            task_success=None,
            recovery=None,
            conditional=None,
            peak=None,
            native_success=None,
            recovery_s=None,
            terminated=None,
            truncated=None,
        )
    return dict(
        outcome="prefix_success",
        task_success=True,
        recovery=False,
        conditional=None,
        peak=None,
        native_success=True,
        recovery_s=None,
        terminated=True,
        truncated=False,
    )


def deploy(ep, cases, starts, cfg, net, scale):
    # Rebuild all physical branches independently before sampling. The policy sees only history.
    sims, results, traces, drifts = {}, {}, {}, {}
    for case in cases:
        key = case["id"]
        info = starts[key]
        if info["outcome"] != "transferred":
            results[key] = early(info)
            continue
        sim = Sim.restore(info["checkpoint"])
        if digest(sim.state()) != digest(info["state"]):
            raise RuntimeError(f"Unpaired restoration {key}")
        sims[key] = sim
        traces[key], drifts[key] = [], []
    round_id = 0
    while sims:
        ids = list(sims)
        noise = [stream("deployment", k, round_id) for k in ids]
        chunks = sample(net, scale, np.stack([sims[k].history for k in ids]), noise, cfg["heun"])
        for k, z, chunk in zip(ids, noise, chunks, strict=True):
            sim = sims[k]
            for a in chunk[: cfg["K"]]:
                applied = np.clip(a, *cfg["bounds"])
                sim.step(applied)
                traces[k].append(dict(sim.state(), requested=a, applied=applied, noise=z))
                if sim.t < len(ep.replay_obs):
                    drifts[k].append(np.linalg.norm(sim.obs[:2] - ep.replay_obs[sim.t, :2]))
                if sim.done or sim.t >= cfg["episode_steps"]:
                    results[k] = finish(sim, traces[k], starts[k], drifts[k], cfg["dt"])
                    del sims[k]
                    break
        round_id += 1
    return dict(results=results, traces=traces)


def evaluate(cfg, out, key, device, ep, base, post, cases):
    arms = read_json(post / "arms.json")
    cases = [dict(c, id=digest([key, c])) for c in cases]
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate scheduled evaluations")
    journal = Journal(out / "journal" / "eval.jsonl")
    net, scale = frozen(base / "model.pt", cfg, device)
    starts = {
        c["id"]: journal.get(c["id"], partial(handoff, ep, c, cfg, net, scale)) for c in cases
    }
    runs, aliases = {}, {}
    for name, arm in arms.items():
        code = arm["model"]
        aliases[name] = code
        if code in runs:
            continue

        def run(code=code):
            model, sc = (
                (net, scale)
                if code == "base"
                else frozen(post / "models" / code / "model.pt", cfg, device)
            )
            if sc.json() != scale.json():
                raise ValueError("Changed student normalizer")
            return deploy(ep, cases, starts, cfg, model, sc)

        runs[code] = journal.get("arm-" + code, run)
    with atomic(out / "traces.json.gz") as tmp:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
            f.write(
                encode(
                    dict(
                        aliases=aliases,
                        starts=starts,
                        traces={k: r["traces"] for k, r in runs.items()},
                    )
                )
            )
    compact = {
        key: {k: v for k, v in info.items() if k not in ("checkpoint", "prefix")}
        for key, info in starts.items()
    }
    write_json(
        out / "evaluation.json",
        dict(
            cases=cases,
            aliases=aliases,
            starts=compact,
            results={k: r["results"] for k, r in runs.items()},
            native="coverage > 0.95",
            study="coverage >= 0.95",
        ),
    )
