"""Declarative study design. No torch, simulator or dataset imports."""

from itertools import product
from math import isfinite
from .geometry import Options
from .io import ROOT, code_id, digest, read_json, versions

STAGES = ("wm", "base", "bank", "screen", "physical", "labels", "post", "eval")
GROUPS = {"diagnostic": STAGES[:5], "pilot-b": STAGES[6:]}
PHASES = ("approach", "contact", "push", "rotation", "alignment")


def windows(n, k, horizon):
    """Eligible times for n real transitions, including a real terminal observation."""
    return range(1, n - k - horizon + 1)


def slices(t, n, k=4, b=8, horizon=16):
    if not 0 < b <= horizon or t not in windows(n, k, horizon):
        raise ValueError("Incomplete history or future")
    q = t + k
    return slice(t, q), slice(q, q + b), slice(q + b, q + horizon)


def resolve(profile, override=None):
    if profile not in ("pilot", "full"):
        raise ValueError(profile)
    cfg = read_json(ROOT / "configs/push.json")
    if profile == "pilot":
        cfg.update(read_json(ROOT / "configs/pilot.json"))
    if override:
        if set(override) - cfg.keys():
            raise ValueError("Unknown configuration keys")
        cfg.update(override)
    validate(cfg)
    return cfg


def validate(c):
    if (c["K"], c["B"], c["H"], c["bounds"], c["dt"], c["radius"]) != (4, 8, 16, [0, 512], 0.1, 15):
        raise ValueError("Time, simulator or control contract changed")
    if c["conditions"] != ["natural", "assisted"]:
        raise ValueError("Both paired proposal conditions are required")
    for k in (
        "refs",
        "wm_steps",
        "base_steps",
        "post_steps",
        "wm_width",
        "batch",
        "heun",
        "checkpoint",
        "screen",
        "label_shard",
        "eval_shard",
        "draws",
        "ccil_nfev",
        "episode_steps",
        "bootstrap",
    ):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(k)
    for k in ("phases", "grid", "seeds"):
        if not c[k] or len(c[k]) != len(set(c[k])):
            raise ValueError(k)
    if (
        not set(c["phases"]).issubset(PHASES)
        or sorted(c["grid"]) != c["grid"]
        or 0 not in c["grid"]
    ):
        raise ValueError("Invalid phases or grid")
    if (
        type(c["proposals"]) is not int
        or c["proposals"] < 1
        or any(type(i) is not int for i in c["seeds"])
    ):
        raise ValueError("Invalid proposal budget or seeds")

    if not all(isfinite(x) for x in c["grid"] + c["assist_profile"] + c["profiles"][c["pulse"]]):
        raise ValueError("Invalid offsets")
    if (
        c["screen"] > c["proposals"]
        or len(c["profiles"][c["pulse"]]) != 4
        or len(c["assist_profile"]) != 4
    ):
        raise ValueError("Invalid screen or pulse shape")
    frac = c["added_fraction"] * c["batch"]
    if not 0 < frac < c["batch"] or int(frac) != frac:
        raise ValueError("Use an integer nonempty split within each batch")
    arch = c["architecture"]
    if (
        set(arch) != {"width", "heads", "blocks", "encoder", "ff"}
        or any(type(v) is not int or v < 1 for v in arch.values())
        or arch["width"] % arch["heads"]
        or arch["width"] % 2
    ):
        raise ValueError("Incompatible transformer dimensions")
    if not 0 < c["ema"] < 1 or not 0 < c["error_quantile"] < 1 or c["warmup"] < 0:
        raise ValueError("Invalid EMA, quantile or schedule")
    if not 0 <= c["weight_decay"] or type(c["warmup"]) is not int:
        raise ValueError("Invalid training schedule")
    if any(type(c[k]) is not bool for k in ("equal_count", "strict", "fixed_diagnostic")):
        raise ValueError("Use JSON booleans for switches")
    Options(**c["solver"])
    for k in (
        "collapse_px",
        "ccil_std",
        "ccil_radius",
        "lr",
        "improvement",
        "min_drift",
        "max_action_delta",
        "assist_radius",
    ):
        if not isfinite(c[k]) or c[k] <= 0:
            raise ValueError(k)


def cases(c, anchors):
    """Include explicit unavailable slots, preserving case IDs even for missing phases."""
    for draw in range(c["draws"]):
        yield dict(kind="nominal", phase="reset", t=0, offset=None, draw=draw)
        for phase in c["phases"]:
            t = anchors.get(phase)
            common = dict(phase=phase, t=t, draw=draw)
            yield dict(common, kind="natural", offset=None)
            for xy in product(c["grid"], repeat=2):
                yield dict(common, kind="controlled", offset=list(xy))


def shards(start, stop, width):
    for i in range(start, stop, width):
        yield [i, min(i + width, stop)]


def preview_selection(c):
    # Abstract design slots only. These IDs can never be frozen or executed.
    return dict(
        train=list(range(165)),
        val=list(range(165, 206)),
        refs=list(range(c["refs"])),
        anchors={},
        fingerprint="UNBOUND",
        condition="software",
    )


def graph(profile, cfg, selection, device, *, source=None, deps=None, cpu_eval=False):
    validate(cfg)
    for group in ("train", "val", "refs"):
        if not selection[group] or len(selection[group]) != len(set(selection[group])):
            raise ValueError(f"Missing or duplicate {group} IDs")
    train, val = set(selection["train"]), set(selection["val"])
    if train & val or not set(selection["refs"]) <= train:
        raise ValueError("Split leakage")
    refs = selection["refs"][: cfg["refs"]]
    if len(refs) < cfg["refs"]:
        raise ValueError("Too few frozen eligible training references")
    if profile == "full" and (len(train), len(val)) != (165, 41):
        raise ValueError("Full profile expects the 165/41 split. Investigate this export first.")
    if profile not in ("pilot", "full") or device not in ("cpu", "cuda:0"):
        raise ValueError("Invalid profile or device")
    if profile == "pilot" and (
        len(cfg["seeds"]) != 1
        or len(refs) != 1
        or cfg["proposals"] > 64
        or len(cfg["grid"]) > 3
        or cfg["draws"] > 2
    ):
        raise ValueError("Expansion requires --profile full")
    versions_used = deps or versions()
    identity = dict(
        schema=1,
        code=source or code_id(),
        dependencies=versions_used,
        data=selection["fingerprint"],
        condition=selection["condition"],
        profile=profile,
        device=device,
        N_policy=1,
        N_WM=len(train),
    )
    # Row identities include the resolved parameters consumed at this stage.
    # Parent identities transitively bind upstream settings. Expanding the cohort
    # or changing a downstream evaluation pulse must not retrain the original rows.
    common = {"K", "H", "B", "dt", "radius", "bounds"}
    training = {"batch", "lr", "warmup", "checkpoint", "weight_decay"}
    teacher = {
        "solver",
        "strict",
        "max_action_delta",
        "improvement",
        "min_drift",
        "ccil_std",
        "ccil_radius",
        "ccil_nfev",
    }
    policy = {"architecture", "ema"}
    settings = {
        "wm": training | {"wm_width", "wm_steps", "error_quantile"},
        "base": training | policy | {"base_steps"},
        "bank": {
            "proposals",
            "assist_profile",
            "assist_radius",
            "collapse_px",
            "heun",
            "conditions",
        },
        "screen": teacher | {"fixed_diagnostic", "screen"},
        "physical": {"screen"},
        "labels": teacher,
        "post": training | policy | {"added_fraction", "post_steps", "equal_count"},
        "eval": {"phases", "grid", "draws", "pulse", "episode_steps", "heun"},
    }
    config_ids = {}
    for stage, keys in settings.items():
        local = {k: cfg[k] for k in keys | common}
        if stage == "eval":
            local["profile_values"] = cfg["profiles"][cfg["pulse"]]
        config_ids[stage] = digest(dict(identity, settings=local))
    cpu = cpu_eval and device != "cpu"
    eval_deps = dict(versions_used, torch="2.7.1+cpu") if cpu else versions_used
    identity.update(eval_device="cpu" if cpu else device, eval_dependencies=eval_deps)
    rows = {stage: [] for stage in STAGES}
    evaluation = {}

    def add(stage, seed, ref=None, parents=(), span=None):
        task = dict(stage=stage, seed=seed, ref=ref, parents=list(parents), span=span)
        ident = digest(
            [
                config_ids[stage],
                task,
                eval_deps if stage == "eval" else None,
                identity["eval_device"] if stage == "eval" else device,
            ]
        )[:24]
        rows[stage].append(dict(task, id=ident, index=len(rows[stage])))
        return ident

    for s in cfg["seeds"]:
        wm = add("wm", s)
        for ref in refs:
            a = selection["anchors"].get(str(ref), {})
            if any(a.get(p, 0) + cfg["K"] >= cfg["episode_steps"] for p in cfg["phases"]):
                raise ValueError("Evaluation budget ends before control transfer")
            schedule = evaluation.setdefault(str(ref), list(cases(cfg, a)))
            b = add("base", s, ref)
            q = add("bank", s, ref, [wm, b])
            x = add("screen", s, ref, [wm, q], [0, cfg["screen"]])
            d = add("physical", s, ref, [q, x])
            parts = [
                add("labels", s, ref, [wm, q, d], span)
                for span in shards(cfg["screen"], cfg["proposals"], cfg["label_shard"])
            ]
            p = add("post", s, ref, [b, q, x, d, *parts])
            for span in shards(0, len(schedule), cfg["eval_shard"]):
                add("eval", s, ref, [b, p], span)
    body = dict(identity, cfg=cfg, refs=refs, rows=rows, evaluation=evaluation)
    return dict(body, manifest=digest(body))


def lookup(m):
    return {r["id"]: r for tasks in m["rows"].values() for r in tasks}


def check(m):
    if m["manifest"] != digest({k: v for k, v in m.items() if k != "manifest"}):
        raise ValueError("Edited or incomplete manifest")
    validate(m["cfg"])
    seen = set()
    for stage in STAGES:
        for i, r in enumerate(m["rows"][stage]):
            if (
                r["index"] != i
                or r["stage"] != stage
                or r["id"] in seen
                or not set(r["parents"]) <= seen
            ):
                raise ValueError("Invalid row index, duplicate or forward reference")
            seen.add(r["id"])
    return m
