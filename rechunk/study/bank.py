"""Frozen-base proposal sampling, independent of teacher acceptance and simulator returns."""

from collections import Counter
import numpy as np
from ..design import PHASES, slices
from ..io import digest, seed, sha256, write_json
from .models import frozen, sample, rollout
from .coordinates import errors


def sources(ep, n, key):
    phases = [p for p in PHASES if ep.phases.get(p)]
    if not phases:
        raise ValueError("No complete stratified training windows")
    rng = np.random.default_rng(seed(key, "sources"))
    seen = Counter()
    for i in range(n):
        if i % len(phases) == 0:
            cycle = rng.permutation(phases)
        phase = str(cycle[i % len(phases)])
        t = int(rng.choice(ep.phases[phase]))
        slices(t, len(ep.actions))
        yield dict(
            draw=i,
            t=t,
            phase=phase,
            repeat=seen[t],
            noise=int(digest([key, "proposal", i])[:15], 16),
        )
        seen[t] += 1


def perturb(key, draw, cfg):
    rng = np.random.default_rng(seed(key, "assist", draw))
    theta = rng.uniform(0, 2 * np.pi)
    radius = cfg["assist_radius"] * cfg["radius"] * np.sqrt(rng.random())
    return np.outer(cfg["assist_profile"], radius * np.array([np.cos(theta), np.sin(theta)]))


def bank(cfg, out, key, device, ep, base, wm):
    fm, policy_scale = frozen(base / "model.pt", cfg, device)
    net, scale = frozen(wm / "model.pt", cfg, device, wm=True)
    parents = dict(base=sha256(base / "model.pt"), wm=sha256(wm / "model.pt"), ref=ep.id, key=key)
    slots = list(sources(ep, cfg["proposals"], key))
    if len(set(s["noise"] for s in slots)) != len(slots):
        raise ValueError("Duplicate proposal noise stream")
    replay_cache = {}
    for start in range(0, len(slots), cfg["batch"]):
        block = slots[start : start + cfg["batch"]]
        h = np.stack([ep.history(s["t"]) for s in block])
        chunks = sample(fm, policy_scale, h, [s["noise"] for s in block], cfg["heun"])
        for s, chunk in zip(block, chunks, strict=True):
            s.update(chunk=chunk, pair=digest([parents, s]))
            s["proposals"] = {}
            t = s["t"]
            if t not in replay_cache:
                replay_cache[t] = rollout(
                    net, scale.h(ep.history(t)), scale.a(ep.actions[t : t + 4])
                )[-1]
            replay = replay_cache[t]
            for cond in cfg["conditions"]:
                off = perturb(key, s["draw"], cfg) if cond == "assisted" else np.zeros((4, 2))
                raw = chunk[:4] + off
                applied = np.clip(raw, *cfg["bounds"])
                predicted = rollout(net, scale.h(ep.history(t)), scale.a(applied))[-1]
                real = ep.history(t + 4)
                query_raw = scale.h(predicted, inv=True)
                query_raw[-2:] = applied[-1]
                delta = applied - ep.actions[t : t + 4]
                s["proposals"][cond] = dict(
                    id=digest([s["pair"], cond, applied]),
                    offset=off,
                    applied=applied,
                    saturated=raw != applied,
                    query=query_raw,
                    replay=scale.h(replay, inv=True),
                    drift=errors(scale.h(predicted, inv=True), real, scale),
                    replay_drift=errors(
                        scale.h(predicted, inv=True), scale.h(replay, inv=True), scale
                    ),
                    drift_normalized=predicted - scale.h(real),
                    prefix_rms_px=np.sqrt(np.mean(delta**2)),
                    near_zero=bool(np.sqrt(np.mean(delta**2)) < cfg["collapse_px"]),
                )
    write_json(
        out / "bank.json",
        dict(
            parents=parents,
            slots=slots,
            scale=scale.json(),
            phases={p: len(ep.phases.get(p, [])) for p in PHASES},
            law="random phase permutation per cycle, uniform t with replacement, paired draws",
        ),
    )
