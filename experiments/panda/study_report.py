"""Re-score native Panda trials from disk and contrast policies within each fit."""

from collections import defaultdict
from itertools import product
from math import isclose, sqrt
from statistics import mean, stdev

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import t as student_t

from rechunk.io import read_json, write_csv, write_text

from . import panda, study_data, study_jobs, study_policy

MATCHED = (("shared_lift", "shared_direct"), ("paired_constrained", "paired_shooting"))
SPLITS = ("controlled", *study_data.EVAL, "natural", "reset")
IDENTITY = ("id", "q", "kind", "phase", "dx_mm", "dy_mm", "draw")
NAMES = {
    "frozen": "Frozen BC",
    "continued": "Continued BC",
    "lift": "PATCH",
    "constrained": "Constrained PATCH",
    "direct": "Direct",
    "shooting": "CCIL-MS",
    "copy": "Copied targets",
    "duplicate": "Duplication",
    "shared_lift": "Shared PATCH",
    "shared_direct": "Shared Direct",
    "paired_constrained": "Paired constrained PATCH",
    "paired_shooting": "Paired CCIL-MS",
}


def _handoffs(root, fit, cfg):
    bank = read_json(root / "base" / f"s{fit}" / "handoffs.json")
    draws = range(cfg["eval_draws"])
    expected = {(0, "reset", "reset", None, None, i) for i in draws}
    for phase, t in study_data.EVAL.items():
        q = t + study_data.K
        expected.update((q, "natural", phase, None, None, i) for i in draws)
        expected.update(
            (q, "controlled", phase, x, y, i)
            for x, y, i in product(cfg["grid_mm"], cfg["grid_mm"], draws)
        )
    keys = {tuple(r[k] for k in IDENTITY[1:]) for r in bank}
    if keys != expected or len(bank) != len(expected) or len({r["id"] for r in bank}) != len(bank):
        raise ValueError(f"Incomplete or duplicated evaluation bank for fit {fit}")
    return bank


def _check_archive(folder, q, rows, goal):
    """Load one handoff group at a time, independently of the study size."""
    n, frames = len(rows), panda.STEPS + 1 - q
    shapes = dict(
        qpos=(n, frames, 16),
        qvel=(n, frames, 15),
        ctrl=(n, frames, 8),
        qacc_warmstart=(n, frames, 15),
        target=(n, 3),
        action=(n, frames - 1, 8),
        contact=(n, frames, 2),
        finger_force=(n, frames, 2),
    )
    path = folder / f"paths-{q}.npz"
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in shapes}
    for field, a in data.items():
        if a.shape != shapes[field] or not np.isfinite(a).all():
            raise ValueError(f"Invalid {field} in {path}")
        if field in panda.STATE_FIELDS and not np.array_equal(
            a[:, 0], [r["state"][field] for r in rows]
        ):
            raise ValueError(f"Changed handoff {field} in {path}")
    if not np.all(data["target"] == goal) or np.any(np.abs(data["action"]) > 1):
        raise ValueError(f"Changed goal or invalid commands in {path}")
    force = data["finger_force"]
    if np.any(force < 0) or not np.array_equal(data["contact"], force > 0):
        raise ValueError(f"Inconsistent finger forces in {path}")
    return study_policy.scores(data)


def _rescore(folder, bank, goal):
    trials = read_json(folder / "trials.json")
    by_q = defaultdict(list)
    for r in bank:
        by_q[r["q"]].append(r)
    if len(trials) != len(bank) or {r["q"] for r in trials} != by_q.keys():
        raise ValueError(f"Incomplete trials at {folder}")
    checked = {}
    for q, starts in by_q.items():
        scores = _check_archive(folder, q, starts, goal)
        saved = [r for r in trials if r["q"] == q]
        for start, r, score in zip(starts, saved, scores, strict=True):
            if any(start[k] != r[k] for k in IDENTITY):
                raise ValueError(f"Changed trial identity at {folder}")
            for k, value in score.items():
                if isinstance(value, bool):
                    same = r[k] is value
                else:
                    same = isclose(r[k], value, rel_tol=0, abs_tol=1e-12)
                if not same:
                    raise ValueError(f"Changed {k} for trial {r['id']} at {folder}")
            checked[r["id"]] = score
    # Always return vectors in frozen bank order before computing paired differences.
    return {k: np.array([checked[r["id"]][k] for r in bank]) for k in scores[0]}


def _cohorts(root, fit, policies, ref):
    """Reconstruct both training membership and the actual supervised pairs."""
    bank = read_json(root / "collection" / f"s{fit}.json")
    if not bank or len({r["id"] for r in bank}) != len(bank):
        raise ValueError(f"Invalid training bank for fit {fit}")
    clean_obs, clean_u = study_policy.windows(ref)
    cohorts = {}
    for p in policies:
        folder = root / "student" / f"s{fit}" / p
        methods = study_jobs.POOLS.get(p, ())
        accepted = [r for r in bank if methods and all(r["results"][m]["ok"] for m in methods)]
        ids = [r["id"] for r in accepted]
        fallback = bool(methods and not ids)
        c = read_json(folder / "cohort.json")
        if c["fallback"] is not fallback or c["ids"] != ids:
            raise ValueError(f"Invalid cohort or fallback for {p} fit {fit}")
        cohorts[p] = c
        path = folder / "added.npz"
        if path.is_file() != bool(ids):
            raise ValueError(f"Unexpected or missing training examples at {folder}")
        if ids:
            times = [r["q"] for r in accepted]
            obs = clean_obs[times] if p == "duplicate" else np.stack([r["obs"] for r in accepted])
            u = (
                clean_u[times]
                if p in ("copy", "duplicate")
                else np.stack([r["results"][methods[0]]["u"] for r in accepted])
            )
            with np.load(path, allow_pickle=False) as archive:
                saved = archive["obs"]
                if (
                    saved.shape != obs.shape
                    or not np.allclose(saved, obs, rtol=0, atol=1e-12)
                    or not np.array_equal(archive["actions"], u)
                ):
                    raise ValueError(f"Changed training examples at {folder}")
    for p, other in MATCHED:
        if p in cohorts and other in cohorts and cohorts[p]["ids"] != cohorts[other]["ids"]:
            raise ValueError(f"Unmatched training IDs for {p} vs {other} fit {fit}")
    return cohorts


def _pairs(policies):
    for p in policies:
        for other in ("continued", "shooting"):
            if p != other and other in policies and (p, other) != ("continued", "shooting"):
                yield p, other
    for p, other in MATCHED:
        if p in policies and other in policies:
            yield p, other


def _fit(root, cfg, fit, ref, tables):
    bank = _handoffs(root, fit, cfg)
    cohorts = _cohorts(root, fit, cfg["policies"], ref)
    groups = defaultdict(list)
    cells = defaultdict(list)
    for i, r in enumerate(bank):
        groups[r["kind"]].append(i)
        if r["kind"] == "controlled":
            groups[r["phase"]].append(i)
            cells[r["phase"], r["dx_mm"], r["dy_mm"]].append(i)
    success = {}
    for p, cohort in cohorts.items():
        arrays = _rescore(root / "student" / f"s{fit}" / p, bank, ref["target"])
        common = dict(seed=fit, policy=p, fallback=cohort["fallback"], labels=len(cohort["ids"]))
        success[p] = arrays["success"]
        for split in SPLITS:
            idx = groups[split]
            tables["seeds"].append(
                dict(
                    **common,
                    split=split,
                    trials=len(idx),
                    **{k: float(a[idx].mean()) for k, a in arrays.items()},
                )
            )
        for (phase, x, y), idx in cells.items():
            tables["cells"].append(
                dict(
                    **common,
                    phase=phase,
                    dx_mm=x,
                    dy_mm=y,
                    trials=len(idx),
                    success=float(success[p][idx].mean()),
                )
            )
    for p, other in _pairs(cfg["policies"]):
        fallback = cohorts[p]["fallback"] or cohorts[other]["fallback"]
        for split in SPLITS:
            idx = groups[split]
            a, b = success[p][idx], success[other][idx]
            wins, losses = int((a & ~b).sum()), int((b & ~a).sum())
            tables["paired-seeds"].append(
                dict(
                    seed=fit,
                    policy=p,
                    comparator=other,
                    split=split,
                    trials=len(idx),
                    wins=wins,
                    losses=losses,
                    fallback=fallback,
                    delta_pp=100 * (wins - losses) / len(idx),
                )
            )


def _summary(rows, keys, seeds):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    for key, group in grouped.items():
        if [r["seed"] for r in group] != seeds or len({r["trials"] for r in group}) != 1:
            raise ValueError(f"Unequal evaluation budgets for {key}")
        active = [r for r in group if not r["fallback"]]
        result = dict(
            zip(keys, key, strict=True),
            fits=len(active),
            trials_per_fit=group[0]["trials"],
            fallback_seeds=[r["seed"] for r in group if r["fallback"]],
            fallbacks=len(group) - len(active),
        )
        if "comparator" in keys:
            values = [r["delta_pp"] for r in active]
            result.update(
                operational_delta_pp=mean(r["delta_pp"] for r in group),
                delta_pp=mean(values) if values else None,
                lo_pp=None,
                hi_pp=None,
            )
            if len(values) > 1:
                width = (
                    float(student_t.ppf(0.975, len(values) - 1)) * stdev(values) / sqrt(len(values))
                )
                result.update(lo_pp=result["delta_pp"] - width, hi_pp=result["delta_pp"] + width)
        else:
            result["operational_success"] = mean(r["success"] for r in group)
            for k in group[0]:
                if k not in keys and k not in ("seed", "trials", "fallback"):
                    result[k] = mean(r[k] for r in active) if active else None
        yield result


def _heatmap(out, phase, cfg, cells, log):
    panel = {(r["policy"], r["dx_mm"], r["dy_mm"]): r for r in cells if r["phase"] == phase}
    offsets = sorted(cfg["grid_mm"])
    policies = cfg["policies"]
    cols, tile = min(3, len(policies)), 58
    size = tile * len(offsets)
    w, h = max(335, size + 116), size + 138
    canvas = Image.new("RGB", (cols * w, ((len(policies) + cols - 1) // cols) * h), "white")
    draw = ImageDraw.Draw(canvas)
    font, label = ImageFont.load_default(size=17), ImageFont.load_default(size=15)

    def text(x, y, value, color="#193245", face=font):
        draw.text((x, y), str(value), fill=color, font=face, anchor="mm")

    for k, p in enumerate(policies):
        cx = k % cols * w + w // 2 + 20
        x0, y0 = cx - size // 2, k // cols * h + 75
        fallback = panel[p, offsets[0], offsets[0]]["fallbacks"]
        text(cx, y0 - 56, NAMES[p])
        if fallback:
            unit = "fit" if fallback == 1 else "fits"
            text(cx, y0 - 34, f"BC fallback in {fallback} {unit}", "#8e4403", label)
        text(x0 - 38, y0 - 12, "dy (mm)", face=label)
        text(cx, y0 + size + 42, "dx (mm)", face=label)
        for i, dy in enumerate(reversed(offsets)):
            y = y0 + i * tile
            text(x0 - 23, y + tile // 2, dy, face=label)
            for j, dx in enumerate(offsets):
                x = x0 + j * tile
                if i == 0:
                    text(x + tile // 2, y0 + size + 16, dx, face=label)
                value = panel[p, dx, dy]["operational_success"]
                color = tuple(
                    int(hi - value * span) for hi, span in ((243, 238), (249, 170), (251, 145))
                )
                draw.rectangle((x, y, x + tile - 2, y + tile - 2), fill=color)
                percentage = f"{100 * value:.1f}".removesuffix(".0")
                text(
                    x + tile // 2,
                    y + tile // 2,
                    f"{percentage}%",
                    "white" if value >= 0.73 else "#020c13",
                )
    path = out / f"heat-{phase}.png"
    canvas.save(path)
    if log.tracker:
        log.tracker.send(lambda w, sdk: w.log({f"figures/hold-{phase}": sdk.Image(str(path))}))


def _markdown(root, summary, paired):
    def pct(r, key):
        return "—" if r[key] is None else f"{100 * r[key]:.2f}"

    lines = [
        "# PandaPickCube · single-reference policy recovery",
        "",
        "Success requires the cube center to stay within 3 cm of the target over the final "
        "11 command frames (0.20 s), with a valid path. Grasp requires simultaneous compressive "
        "cube contact at both fingers. Lift means above 10 cm. Drop means at or below 5 cm after "
        "lift. All three are measured from handoff onward, including inherited events. Rates "
        "use every trial, including failures. See seeds.csv for inherited contacts and lift.",
        "",
        "Controlled offsets are requested lateral shifts in mm. Each phase has equal weight. "
        "Natural starts use fresh frozen-policy prefixes. Reset trials run from the original "
        "initial state. Each fit has equal weight. An empty training pool falls back to continued "
        "BC. Method rates exclude those fits. Operational rates and heatmaps include them.",
        "",
        "| Policy | Split | Trials/fit | Fits | BC fallbacks | Hold % | Operational % | Grasp % | Lift % | Drop % | Valid % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for r in summary:
            if r["split"] == split:
                rates = " | ".join(
                    pct(r, k)
                    for k in ("success", "operational_success", "grasp", "lift", "drop", "valid")
                )
                lines.append(
                    f"| {NAMES[r['policy']]} | {split} | {r['trials_per_fit']} | {r['fits']} | {r['fallbacks']} | {rates} |"
                )
    lines.extend(
        [
            "",
            "## Paired hold success on all controlled starts",
            "",
            "Policy minus comparator in percentage points. Descriptive 95% Student t intervals use "
            "paired fit differences on one demonstration. A pair with either policy falling back "
            "is excluded. See paired.csv for all splits and operational differences.",
            "",
            "| Policy | Comparator | Fits | BC fallbacks | Difference | 95% interval |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in paired:
        if r["split"] == "controlled":
            delta = "—" if not r["fits"] else f"{r['delta_pp']:+.2f}"
            interval = "—" if r["fits"] < 2 else f"[{r['lo_pp']:+.2f}, {r['hi_pp']:+.2f}]"
            lines.append(
                f"| {NAMES[r['policy']]} | {NAMES[r['comparator']]} | {r['fits']} | {r['fallbacks']} | {delta} | {interval} |"
            )
    lines.extend(["", "## Operational hold success by requested offset", ""])
    for phase in study_data.EVAL:
        lines.extend([f"![{phase}](heat-{phase}.png)", ""])
    return "\n".join(lines) + "\n" + (root / "collection" / "yield.md").read_text()


def report(root, cfg, out, log):
    """Audit the shared handoffs before writing any figures or logging metrics."""
    for k in ("seeds", "policies", "grid_mm"):
        if not cfg[k] or len(set(cfg[k])) != len(cfg[k]):
            raise ValueError(f"Expected nonempty, distinct {k}")
    if cfg["eval_draws"] < 1:
        raise ValueError("Expected at least one evaluation draw")
    tables = defaultdict(list)
    ref = study_data.reference()
    for fit in cfg["seeds"]:
        _fit(root, cfg, fit, ref, tables)
    summary = list(_summary(tables["seeds"], ("policy", "split"), cfg["seeds"]))
    paired = list(_summary(tables["paired-seeds"], ("policy", "comparator", "split"), cfg["seeds"]))
    cells = list(_summary(tables["cells"], ("policy", "phase", "dx_mm", "dy_mm"), cfg["seeds"]))
    write_csv(out / "seeds.csv", tables["seeds"])
    write_csv(out / "paired-seeds.csv", tables["paired-seeds"])
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired.csv", paired)
    write_csv(out / "grid.csv", cells)
    text = _markdown(root, summary, paired)
    if cfg.get("profile") == "smoke":
        text = "**Software check only. Synthetic proposal and shortened budgets.**\n\n" + text
    if cfg.get("video"):
        movies = [root / f"student/s{s}/{p}" for s in cfg["seeds"] for p in cfg["policies"]]
        missing = [
            str(folder.relative_to(root))
            for folder in movies
            if not read_json(folder / "movie.json")["rendered"]
            or not (folder / "closure.gif").is_file()
        ]
        log.metrics("motion", dict(missing=len(missing), expected=len(movies)))
        if missing:
            text += (
                "\n## Missing renders\n\nReplay the saved closure.npz files in "
                + ", ".join(missing)
                + ".\n"
            )
    write_text(out / "report.md", text)
    for row in summary:
        log.metrics(f"hold/{row['split']}/{row['policy']}", row)
    for row in paired:
        log.metrics(f"paired/{row['split']}/{row['policy']}_vs_{row['comparator']}", row)
    for phase in study_data.EVAL:
        _heatmap(out, phase, cfg, cells, log)
