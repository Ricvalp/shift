"""Frozen design and data lineage for the pendulum addendum."""

from argparse import Namespace
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from rechunk.io import atomic, code_id, digest, sha256, versions, write_csv, write_json
from rechunk.recovery import cli
from rechunk.recovery import pendulum as plant

from . import history

SCHEMA = 1
HORIZONS = [1, 2, 4, 8, 16, 32, 64]
PILOT = [1, 2, 8, 32, 64]
FOCUS = [8, 32, 64]
LEGACY = ["unchanged", "shooting", "direct", "fixed", "lift"]
NEW = ["constrained", "shared", "combined"]
PRIMARY = ["d3c3s3", "d3c4s3", "d2.5c3s3"]
PHYSICAL = PRIMARY + ["d2.5c2.5s3", "d2.5c4s3"]
CROSS = ["d3c3s4", "d3c4s4"]
CELLS = PHYSICAL + CROSS
STAGES = [
    "audit",
    "prepare",
    "directions",
    "oracle",
    "margin",
    "limits",
    "methods",
    "sensitivity",
    "fixture",
    "panel",
    "scaling",
    "mismatch",
    "paths",
    "utility",
    "report",
    "inspect",
    "publish",
]
SOLVES = ("limits", "methods", "sensitivity", "mismatch")
SCALE = plant.STATE_SCALE


@dataclass(frozen=True)
class Cell:
    D: float
    C: float
    S: float
    gravity_offset: float = 0.0
    protocol: str = "recorded"

    @property
    def name(self):
        return f"d{self.D:g}c{self.C:g}s{self.S:g}"

    @property
    def physics(self):
        return f"d{self.D:g}c{self.C:g}s3"

    @property
    def tag(self):
        if not self.gravity_offset:
            return self.name
        return f"{self.name}-{self.protocol}-g{round(100 * self.gravity_offset):+d}"

    def spec(self):
        return dict(**asdict(self), tag=self.tag, physics=self.physics)


def cell(name):
    if name not in CELLS:
        raise ValueError(name)
    d, rest = name[1:].split("c")
    c, s = rest.split("s")
    return Cell(float(d), float(c), float(s))


def cells(stage, selected=None, expanded=False):
    names = {
        "limits": CELLS,
        "methods": PHYSICAL if expanded else PRIMARY,
        "sensitivity": PRIMARY,
        "directions": PHYSICAL,
        "oracle": PHYSICAL,
        "margin": [PRIMARY[0], PRIMARY[2]],
        "mismatch": [PRIMARY[0], PRIMARY[2]],
    }[stage]
    for name in names:
        if selected and name not in selected:
            continue
        spec = cell(name)
        if stage == "mismatch":
            for g in (-0.05, -0.02, 0.02, 0.05):
                for protocol in ("replay", "recorded"):
                    yield Cell(spec.D, spec.C, spec.S, g, protocol)
        else:
            yield spec


def methods(stage, spec, focused):
    if stage == "limits":
        return LEGACY if spec.S == 3 else ["lift", "direct"]
    if stage == "methods":
        return NEW + (["shared_direct"] if focused else [])
    if stage == "mismatch":
        return ["lift", "shared", "constrained", "direct"]
    if stage == "sensitivity":
        return ["constrained_half"]
    return []


def default_cfg(seed):
    cfg = cli.resolve(
        Namespace(task="pendulum", profile="full", config=None, seed=3321, workers=1), plant
    )
    cfg["data_seed"] = seed
    return cfg


def manifest(args):
    path = Path(__file__).parent
    extra = {p.name: sha256(p) for p in path.iterdir() if p.suffix in (".py", ".md")}
    deps = versions()
    for name in ("pillow", "wandb"):
        try:
            deps[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            deps[name] = None
    return dict(
        schema=SCHEMA,
        experiment="pendulum-boundary",
        profile=args.profile,
        code=code_id(),
        extension=extra,
        dependencies=deps,
        seed=3321,
        source=None if args.reconstruct else str(args.source.resolve()),
        cfg=default_cfg(args.data_seed),
        P=args.policy_limit,
        debug_start=args.start,
        oracle_budget=args.budget,
        equality_tol=1e-8,
        max_radius_tau=4,
        horizons=PILOT if args.profile == "pilot" else HORIZONS,
        matrix=[cell(n).spec() for n in CELLS],
        numerical_scale=3,
        device="cpu",
        resource="CPU float64 (optional BC fit float32)",
    )


def collect(initial, steps, D, *, noise=0.0, seed=3321):
    """Feedback after EVERY applied torque. Same raw policy as plant.expert."""
    if D not in (2.5, 3.0):
        raise ValueError("This design uses clean D=2.5 or D=3")
    x = np.empty((len(initial), steps + 1, 2))
    x[:, 0] = initial
    u = np.empty((len(initial), steps, 1))
    e = plant._stream(seed, 10).normal(size=u.shape) if noise else None
    for t in range(steps):
        cmd = np.clip(plant.expert(x[:, t]), -D, D)
        if noise:
            cmd = cmd + noise * e[:, t]
        u[:, t] = np.clip(cmd, -D, D).astype(np.float32)
        x[:, t + 1] = plant.exact_step(x[:, t], u[:, t])
    return x, u


def conservative(data):
    x, u = collect(data["x"][:, 0], 499, 2.5)
    vx, vu = collect(data["val_x"][:, 0], 499, 2.5)
    return dict(data, x=x, u=u, x_next=x[:, 1:], val_x=vx, val_u=vu)


def check_master(data, bank):
    if (
        data["x"].shape != (8, 500, 2)
        or data["u"].shape != (8, 499, 1)
        or data["val_x"].shape != (2, 500, 2)
        or len(bank["starts"]) != 400
        or bank["epsilon"] != 0.1 * bank["tau"]
        or bank["tau"] <= 0
        or np.max(abs(data["u"])) > 3
        or not all(np.isfinite(a).all() for a in data.values())
    ):
        raise ValueError("Expected finite full 1A archive")
    anchors = {}
    for j, s in enumerate(bank["starts"]):
        i, t = s["episode"], s["time"]
        if (
            s["start"] != j
            or s["anchor"] != j // 8
            or not 0 <= i < 8
            or not 0 <= t < 436
            or s["episode_id"] != data["train_ids"][i]
            or s["direction"] != j % 2
            or s["radius"] != [0.5, 1, 2, 4][j // 2 % 4]
            or abs(s["query"][1]) > bank["envelope"]
            or anchors.setdefault(j // 8, (i, t)) != (i, t)
        ):
            raise ValueError(f"Bad master key {j}")
        off = (np.asarray(s["query"]) - data["x"][i, t]) / SCALE
        if not np.isclose(np.linalg.norm(off), s["radius"] * bank["tau"], rtol=0, atol=2e-14):
            raise ValueError(f"Wrong displacement {j}")
    if len(set(anchors.values())) != 50:
        raise ValueError("Duplicate windows")


def upright(x):
    return np.cos(x[..., 0]) <= -np.cos(np.deg2rad(8.0))


def phase(x):
    # Pre-action, sustained upright and slow for half a second.
    return (
        "stabilized"
        if len(x) >= 25 and upright(x[-25:]).all() and np.max(abs(x[-25:, 1])) <= 0.5
        else "swing"
    )


def shifted(s, original, data, envelope):
    i, t = s["episode"], s["time"]
    off = np.asarray(s["query"]) - original["x"][i, t]
    q = np.asarray(s["query"]) if original is data else data["x"][i, t] + off
    return dict(
        s,
        query=q.tolist(),
        offset=(off / SCALE).tolist(),
        eligible=bool(abs(q[1]) <= envelope),
        phase=phase(data["x"][i, : t + 1]),
    )


def select_focus(data, bank):
    categories = {True: [], False: []}
    for s in bank["starts"][::8]:
        t = s["time"]
        sat = np.any(abs(data["u"][s["episode"], t : t + 64]) == 3)
        categories[bool(sat)].append(s["anchor"])
    ordered = [
        a for pair in zip(categories[True][:2], categories[False][:2], strict=False) for a in pair
    ]
    return (ordered + [i for i in range(50) if i not in ordered])[:4]


def cohort(meta, bank):
    if meta["debug_start"] is not None:
        return [bank["starts"][meta["debug_start"]]]
    if meta["profile"] == "pilot":
        return [
            s
            for s in bank["starts"]
            if s["anchor"] in bank["focus"][:2] and s["radius"] in (0.5, 4) and s["direction"] == 0
        ]
    return bank["starts"]


def expert_rows(data, D, original):
    for group in ("", "val_"):
        for i, (x, u) in enumerate(zip(data[group + "x"], data[group + "u"], strict=True)):
            up = upright(x)
            first = np.flatnonzero(up)
            dx = x - original[group + "x"][i]
            dx[:, 0] = np.arctan2(np.sin(dx[:, 0]), np.cos(dx[:, 0]))
            yield dict(
                D=D,
                role=group[:-1] or "train",
                episode_id=data[group + "ids" if group else "train_ids"][i],
                occupancy=up.mean(),
                first_upright_s=first[0] * plant.DT if len(first) else None,
                capture_s=next((k * plant.DT for k in first if k <= 400 and up[k:].all()), None),
                hold=bool(up[-100:].all()),
                saturation=(abs(u) >= D).mean(),
                peak_speed=abs(x[:, 1]).max(),
                rms_speed=np.sqrt(np.mean(x[:, 1] ** 2)),
                trajectory_rms=np.sqrt(np.mean(np.sum((dx / SCALE) ** 2, axis=1))),
            )


def prepare(meta, folder):
    cfg = meta["cfg"]
    if meta["source"]:
        src, bank, data = history.master(Path(meta["source"]))
        m = src["manifest"]
        if (
            m["cfg"] != cfg
            or m["seed"] != meta["seed"]
            or m["profile"] != "full"
            or m["code"] != meta["code"]
            or m["device"] != "cpu"
            or m["cells"]["exact"] != {"kind": "exact"}
        ):
            raise ValueError(
                "Source differs from frozen full protocol. Use --reconstruct in a fresh tree."
            )
        src["status"] = "verified historical inputs"
    else:
        from rechunk.recovery.swing import cases

        data = plant.data(cfg, 8, 0, cfg["data_seed"])
        bank = cases(data, cfg)
        src = dict(
            status="reconstruction" if cfg["data_seed"] == 3321 else "independent replication",
            arrays=history.fingerprints(data),
            bank=digest(bank),
        )
    check_master(data, bank)
    bank = dict(bank, focus=select_focus(data, bank), bank_id=digest([src["bank"], src["arrays"]]))
    write_json(folder / "bank.json", bank)
    rows = []
    queries = []
    for D, archive in [(3.0, data), (2.5, conservative(data))]:
        with atomic(folder / f"d{D:g}.npz") as path:
            np.savez_compressed(path, **archive)
        src[f"d{D:g}"] = history.fingerprints(archive)
        rows.extend(expert_rows(archive, D, data))
        for s in bank["starts"]:
            q = shifted(s, data, archive, bank["envelope"])
            queries.append(
                dict(
                    D=D,
                    bank_id=bank["bank_id"],
                    **{k: v for k, v in q.items() if not k.startswith("one_step")},
                )
            )
    write_json(folder / "inputs.json", src)
    write_csv(folder / "queries.csv", queries)
    write_csv(folder / "expert.csv", rows)
