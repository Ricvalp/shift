"""Full 1B replication with eight-command prefixes, corrections and deployments.

The existing recovery runner owns training, evaluation, resumability and logging.
Keep this wrapper outside rechunk so its source fingerprint stays comparable to
the K=4 study. Reporting uses only completed, saved trajectories.
"""

import statistics
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments import pushing_seeds
from rechunk.io import digest, read_json, sha256, write_csv, write_text

from .design import CELLS, DISPLAY, PAIRS, SPLITS, check_groups, slug

CONFIG = Path(__file__).with_name("k8.json")
POLICIES = (
    "Base",
    "Continued BC",
    "Duplication",
    "Copied",
    "Fixed",
    "Direct",
    "ReCHUNK",
    "Shooting",
    "Paired lift",
    "Paired direct",
    "Matched PATCH",
    "Matched shooting",
)


def command(root: Path, seed: int, mode: str, resume: bool) -> list[str]:
    """Build the native CLI arguments without touching the output directory."""
    if digest(read_json(CONFIG)) != digest({"K": 8}):
        raise ValueError("Stage 2 must change only K to 8")
    return [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "rechunk",
        "recovery",
        "pushing",
        "--shooting",
        "--profile",
        "full",
        "--seed",
        str(seed),
        "--config",
        str(CONFIG.resolve()),
        "--out",
        str(root / f"seed-{seed}"),
        "--wandb",
        mode,
        *(["--resume"] if resume else []),
    ]


def _check_manifest(meta, seed, k):
    cfg = meta["cfg"]
    if (
        (meta["experiment"], meta["profile"], meta["device"], meta["seed"])
        != ("pushing", "full", "cpu", seed)
        or (cfg["K"], cfg["B"], cfg["H"], cfg["data_seed"]) != (k, 8, 16, 3321)
        or meta["cells"] != {c: {"kind": c} for c in CELLS}
        or (cfg.get("restarts"), cfg.get("lm_steps")) != (8, 50)
    ):
        raise ValueError(f"Expected full shooting study for seed {seed}, K={k}")


def _check_prefix(a, b, *, training):
    # Each K=8 draw extends the original four commands. The physical state
    # reached after eight commands is deliberately allowed to differ.
    fields = ("prefix", "requested") if training else ("prefix",)
    if any(len(a[f]) != 4 or len(b[f]) != 8 or b[f][:4] != a[f] for f in fields):
        raise ValueError("Unexpected change to the original prefix")
    skip = {*fields, "state"}
    if {k: v for k, v in a.items() if k not in skip} != {
        k: v for k, v in b.items() if k not in skip
    }:
        raise ValueError("Mismatched prefix metadata")


def _check_draws(old, new, cfg):
    previous = read_json(old / "proposals.json")
    current = read_json(new / "proposals.json")
    if len(previous) != 2 * len(cfg["train_times"]) * cfg["draws"]:
        raise ValueError("Incomplete proposal bank")
    for a, b in zip(previous, current, strict=True):
        _check_prefix(a, b, training=True)
    original = read_json(old / "handoffs.json")
    updated_groups = read_json(new / "handoffs.json")
    check_groups(original, dict(cfg, K=4))
    check_groups(updated_groups, cfg)
    for prior, fresh in zip(original, updated_groups, strict=True):
        phase, t, rows = prior
        if phase == "nominal":
            if prior != fresh:
                raise ValueError("Reset evaluation changed")
            continue
        name, q, updated = fresh
        if phase != name or q != t + 4 or q != cfg["phases"][phase] + 8:
            raise ValueError("Incorrect eight-step handoff")
        for a, b in zip(rows, updated, strict=True):
            _check_prefix(a, b, training=False)


def _check_cohorts(directory):
    """Verify matched IDs, including the empty-set fallback, before averaging."""
    ids = {}
    for policy in POLICIES:
        if policy == "Base":
            continue
        path = directory / "students" / slug(policy) / "cohort.json"
        row = read_json(path)
        ids[policy] = row["ids"]
        if (
            row["policy"] != policy
            or ids[policy] != sorted(set(ids[policy]))
            or row["fallback"] != (policy != "Continued BC" and not ids[policy])
        ):
            raise ValueError(f"Inconsistent training cohort in {path}")
    for other, left, right in (
        ("Shooting", "Matched PATCH", "Matched shooting"),
        ("Direct", "Paired lift", "Paired direct"),
    ):
        common = sorted(set(ids["ReCHUNK"]) & set(ids[other]))
        if ids[left] != common or ids[right] != common:
            raise ValueError(f"Incorrect matched starts for {other} in {directory}")
    return ids


def validate(root: Path, seed: int, source: Path) -> None:
    """Verify one full replication against its original K=4 training seed."""
    new = root / f"seed-{seed}"
    prior = read_json(source / "manifest.json")
    meta = read_json(new / "manifest.json")
    _check_manifest(prior, seed, 4)
    _check_manifest(meta, seed, 8)
    # 3321 originally imported K=4 inputs. Never reuse that proposal bank here.
    expected = dict(prior, cfg=dict(prior["cfg"], K=8))
    expected.pop("reuse", None)
    if digest(meta) != digest(expected):
        raise ValueError("Only K may change from the original full protocol")
    pushing_seeds._verify(source, prior)
    pushing_seeds._verify(new, meta)
    progress = read_json(new / "progress.json")
    if progress["pending"] or sorted(progress["completed"]) != sorted(CELLS):
        raise ValueError(f"Incomplete Stage 2 run for seed {seed}")

    # Training of the base and world models is independent of K. WM Torch
    # archives encode a random temporary filename, so compare the validated
    # fit identity, learning curves and chosen checkpoint metrics instead.
    unchanged = ["base/data.npz", "base/learning.csv", "base/policy.pt"]
    for cell in CELLS:
        unchanged.append(f"{cell}/students/continued-bc/policy.pt")
        if cell != "exact":
            unchanged.extend((f"{cell}/learning.csv", f"{cell}/validation.json"))
        for name in ("handoffs.json", "proposals.json"):
            if sha256(new / cell / name) != sha256(new / "base" / name):
                raise ValueError(f"Unpaired {name} in {cell}")
    for name in unchanged:
        if sha256(new / name) != sha256(source / name):
            raise ValueError(f"Unexpected change in K-independent input or fit {name}")
    _check_draws(source / "base", new / "base", meta["cfg"])


def _scores(directory, groups, expert, goal):
    """Preserve native group and row order when pairing autonomous trajectories."""
    import numpy as np

    from .metrics import METRICS, score

    parts = defaultdict(list)
    for i, (_, q, rows) in enumerate(groups):
        with np.load(directory / f"eval-{i}.npz", allow_pickle=False) as archive:
            x = archive["x"]
            if not np.array_equal(archive["goal"], goal) or not np.array_equal(
                x[:, 0], [row["state"] for row in rows]
            ):
                raise ValueError(f"Changed goal or handoff states in {directory}, group {i}")
        values = score(x, expert[q:], goal)
        types = np.array([row["type"] for row in rows])
        for split in set(types):
            parts[split].append({k: values[k][types == split] for k in METRICS})
    return {
        s: {k: np.concatenate([r[k] for r in rows]) for k in METRICS} for s, rows in parts.items()
    }


def _measurements(run, cell, seed, groups, expert, goal):
    import numpy as np

    from .metrics import paired

    base = run / cell
    table = pushing_seeds._table(base / "policy.csv", "policy")
    if table.keys() != {(policy,) for policy in POLICIES}:
        raise ValueError(f"Expected all twelve policies for {base}")
    ids = _check_cohorts(base)
    results = {}
    policies, contrasts = [], []
    for policy in POLICIES:
        directory = base if policy == "Base" else base / "students" / slug(policy)
        row = table[policy,]
        fallback = policy not in ("Base", "Continued BC") and int(row["distinct_labels"]) == 0
        if row["fallback"] != str(fallback) or int(row["distinct_labels"]) != len(
            ids.get(policy, [])
        ):
            raise ValueError(f"Inconsistent label count or fallback flag for {policy}")
        results[policy] = _scores(directory, groups, expert, goal)
        for split in SPLITS:
            values = results[policy][split]
            n = len(values["success"])
            means = {k: float(np.mean(v)) for k, v in values.items()}
            if n != int(row[f"{split}_trials"]) or any(
                means[k] != float(row[f"{split}_{k}"])
                for k in ("success", "final_success", "min_goal_error")
            ):
                raise ValueError(f"Saved evaluation disagrees for {base}, {policy}, {split}")
            policies.append(
                dict(
                    seed=seed,
                    cell=cell,
                    policy=policy,
                    type=split,
                    trials=n,
                    available=not fallback,
                    **means,
                )
            )
    for left, right in PAIRS:
        available = all(table[p,]["fallback"] == "False" for p in (left, right))
        for split in SPLITS:
            a, b = results[left][split], results[right][split]
            contrasts.append(
                dict(
                    seed=seed,
                    cell=cell,
                    left=left,
                    right=right,
                    type=split,
                    trials=len(a["success"]),
                    available=available,
                    **(paired(a, b) if available else {}),
                )
            )
    return policies, contrasts


def _means(rows, keys, metrics):
    """Equal seed weights. Never count BC fallback scores as successful fits."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, group in groups.items():
        active = [r for r in group if r["available"]]
        out = dict(zip(keys, key, strict=True))
        out.update(n=len(active), missing_seeds=[r["seed"] for r in group if not r["available"]])
        for metric in metrics:
            vals = [r[metric] for r in active]
            out[metric] = statistics.fmean(vals) if vals else None
            out["sd_" + metric] = statistics.stdev(vals) if len(vals) > 1 else None
        yield out


def _markdown(rows, deltas, seeds, trials):
    def name(policy):
        return DISPLAY.get(policy, policy)

    def gain(row, event):
        if not row["n"]:
            return "—"
        sd = row[f"sd_delta_{event}"]
        value = f"{100 * row[f'delta_{event}']:+.2f}"
        return value if sd is None else value + f" ± {100 * sd:.2f}"

    lines = [
        "# Planar pushing with eight-command prefixes and eight-command deployment",
        "",
        (
            "All students predict 16 commands. Both the correction and execution horizons "
            "are eight. Changing the prefix changes the handoff states and the remaining episode "
            "duration. Compare methods within this stage. Use Stage 1 to isolate replanning."
        ),
        "",
        (
            f"Controlled trials ({trials:,} per fit). Success requires the T to be within 2 cm "
            "and 0.15 rad in the same frame. Tracking uses the expert at the same time. "
            "Pose errors average all frames after the initial state. N counts available fits, "
            "excluding fallback policies. Matched comparisons use each pair's own shared examples."
        ),
        "",
        (
            "Paired differences are left minus right in percentage points, mean ± sample SD "
            "across fits. A single fit has no SD. CSV success rates use fractions. "
            "Negative tracking error differences favor the left method."
        ),
        "",
        (
            "[Per-policy means](policies.csv) · [Per-seed scores](policy-seeds.csv) · "
            "[PATCH comparisons](summary.csv) · [All paired deltas](paired-tracking.csv)"
        ),
        "",
        " · ".join(f"[Motion {s}](../seed-{s}/motion.html)" for s in seeds),
    ]
    index = {(r["policy"], r["cell"]): r for r in rows if r["type"] == "controlled"}
    pairs = {(r["left"], r["right"], r["cell"]): r for r in deltas if r["type"] == "controlled"}
    for cell in CELLS:
        lines.extend(
            [
                "",
                f"## {cell.capitalize()} dynamics",
                "",
                "| Policy | N | Any % | Final % | State @4 | State @8 | T position (mm) | Angle (rad) |",
                "|---|" + "---:|" * 7,
            ]
        )
        for policy in POLICIES:
            r = index[policy, cell]
            values = (
                f"{100 * r['success']:.2f} | {100 * r['final_success']:.2f} | "
                f"{r['state_error_4']:.5f} | {r['state_error_8']:.5f} | "
                f"{1000 * r['position_error_m_mean']:.3f} | {r['rotation_error_rad_mean']:.5f}"
                if r["n"]
                else "— | — | — | — | — | —"
            )
            lines.append(f"| {name(policy)} | {r['n']} | {values} |")
        lines.extend(["", "| Left | Right | N | Δ any | Δ final |", "|---|---|---:|---:|---:|"])
        for left, right in PAIRS:
            r = pairs[left, right, cell]
            lines.append(
                f"| {name(left)} | {name(right)} | {r['n']} | "
                f"{gain(r, 'success')} | {gain(r, 'final_success')} |"
            )
    return "\n".join(lines) + "\n"


def report(root: Path, seeds: list[int]) -> None:
    """Publish a complete report after validation. Identical resumes are read-only."""
    import numpy as np

    from .metrics import METRICS

    seeds = sorted(seeds)
    runs = [root / f"seed-{seed}" for seed in seeds]
    for seed, run in zip(seeds, runs, strict=True):
        _check_manifest(read_json(run / "manifest.json"), seed, 8)
    with TemporaryDirectory(dir=root) as temp:
        out = Path(temp) / "report"
        pushing_seeds.summarize(runs, out)
        policies, contrasts = [], []
        for seed, run in zip(seeds, runs, strict=True):
            groups = read_json(run / "base/handoffs.json")
            with np.load(run / "base/data.npz", allow_pickle=False) as data:
                expert, goal = data["x"][0], data["goal"]
            for cell in CELLS:
                scores, pairs = _measurements(run, cell, seed, groups, expert, goal)
                policies.extend(scores)
                contrasts.extend(pairs)
        means = list(_means(policies, ("cell", "policy", "type"), METRICS))
        keys = ("cell", "left", "right", "type")
        deltas = list(_means(contrasts, keys, tuple("delta_" + k for k in METRICS)))
        write_csv(out / "policy-seeds.csv", policies)
        write_csv(out / "policies.csv", means)
        write_csv(out / "paired-tracking-seeds.csv", contrasts)
        write_csv(out / "paired-tracking.csv", deltas)
        trials = {r["trials"] for r in policies if r["type"] == "controlled"}
        if len(trials) != 1:
            raise ValueError("Inconsistent controlled trial counts")
        write_text(out / "report.md", _markdown(means, deltas, seeds, trials.pop()))
        dest = root / "report"
        if not dest.exists():
            out.rename(dest)
        elif any(
            not (dest / f.name).is_file() or sha256(dest / f.name) != sha256(f)
            for f in out.iterdir()
        ):
            raise FileExistsError(f"Refusing to overwrite a different report at {dest}")
