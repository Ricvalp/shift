"""One demonstration, one frozen flow policy, matched offline supervision.

An attempted label is always a prediction made *before* opening its physical
audit. Students only see a full physical state and H velocity commands.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from functools import partial

import numpy as np
import torch

from ..artifacts import Journal
from ..geometry.linear import inf
from ..geometry.options import Options
from ..io import atomic, read_json, seed, write_csv, write_json
from ..study.models import Flow
from ..study.training import save
from . import pushing as p
from .diagnostics import aggregated, compare, derivative_error, rejection_counts
from .pushing_comparison import POLICY_PAIRS, policy_comparison, shared_ids, teacher_comparison
from .shooting import shoot
from .transport import correct, dynamics, pushing_state_weights


def _net(cfg):
    w = cfg["policy_width"]
    return Flow(cfg["H"], w, 4, 4 * w, w, cfg["policy_blocks"], obs_dim=8)


def _windows(data, h):
    u = data["u"][0]
    return data["x"][0, : len(u) - h + 1], np.stack([u[i : i + h] for i in range(len(u) - h + 1)])


def _added_indices(size, count, gen, device, two_windows):
    """Draw source IDs just as in single-window training, then select the second block.

    Both blocks have the same sorted proposal IDs. Selecting by batch position keeps
    the two groups equally frequent without consuming any additional random draws.
    """
    if two_windows and (size % 2 or count % 2):
        raise ValueError("Expected two equal training blocks and an even augmented batch")
    sources = size // 2 if two_windows else size
    ids = torch.randint(sources, (count,), generator=gen, device=device)
    if two_windows:
        ids[count // 2 :] += sources
    return ids


def train(cfg, examples, extra, key, device, out, log, parent=None, *, two_windows=False):
    """Clone raw and EMA weights, reset optimizer and use paired batches."""
    out.mkdir(parents=True, exist_ok=True)
    total = cfg["base_steps"] if parent is None else cfg["post_steps"]
    batch = cfg["policy_batch"]
    torch.manual_seed(key)
    net = _net(cfg).to(device)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["policy_lr"], weight_decay=1e-4)
    gen = torch.Generator(device=device).manual_seed(key)

    def pair(values):
        x, u = values
        if (
            not len(x)
            or u.shape != (len(x), cfg["H"], 2)
            or x.shape != (len(x), 8)
            or not np.isfinite(x).all()
            or not np.isfinite(u).all()
            or np.any(abs(u) > p.ACTION_LIMIT)
        ):
            raise ValueError("Invalid post-training pairs")
        return tuple(
            torch.as_tensor(a, dtype=torch.float32, device=device)
            for a in (x / p.STATE_SCALE, u / p.ACTION_LIMIT)
        )

    if two_windows and (extra is None or parent is None):
        raise ValueError("Paired windows require a nonempty post-training cohort")
    ds = pair(examples)
    added = pair(extra) if extra is not None else ds
    curve = []
    start = 0
    if parent is not None:
        net.load_state_dict(parent["weights"])
        avg.load_state_dict(parent["ema"])
    ck = out / "policy.pt"
    if ck.exists():
        record = torch.load(ck, map_location="cpu", weights_only=True)
        start = record["step"]
        net.load_state_dict(record["weights"])
        avg.load_state_dict(record["ema"])
        gen.set_state(record["rng"])
        opt.load_state_dict(record["optimizer"])
        curve = record["curve"]
    acc = 0.0
    since = 0
    for step in range(start + 1, total + 1):
        ids = [
            torch.randint(len(ds[0]), (batch // 2,), generator=gen, device=device),
            _added_indices(len(added[0]), batch // 2, gen, device, two_windows),
        ]
        h, y = [torch.cat((a[ids[0]], b[ids[1]])) for a, b in zip(ds, added, strict=True)]
        noise = torch.randn(y.shape, generator=gen, device=device)
        t = torch.rand((batch, 1, 1), generator=gen, device=device)
        loss = (net((1 - t) * noise + t * y, t, h) - (y - noise)).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite policy loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for a, w in zip(avg.parameters(), net.parameters(), strict=True):
                a.lerp_(w, 0.01)
        acc += loss.item()
        since += 1
        if step == 1 or step % 100 == 0 or step == total:
            row = dict(
                step=step,
                mean_loss=acc / since,
                grad_norm=norm.item(),
                lr=cfg["policy_lr"],
                examples=step * batch,
                added_examples=0 if extra is None else step * batch // 2,
            )
            log(step, row)
            curve.append(row)
            since, acc = 0, 0.0
        if step % 500 == 0 or step == total:
            save(
                ck,
                dict(
                    weights=net.state_dict(),
                    ema=avg.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step,
                    rng=gen.get_state(),
                    curve=curve,
                ),
            )
    write_csv(out / "learning.csv", curve)
    return avg


def load(cfg, path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = _net(cfg)
    net.load_state_dict(ck["ema"])
    return ck, net.eval().requires_grad_(False).to(device)


@torch.no_grad()
def sample(net, x, cfg, rng):
    device = net.pos.device
    h = torch.as_tensor(x / p.STATE_SCALE, dtype=torch.float32, device=device)
    y = torch.from_numpy(rng.standard_normal((len(x), cfg["H"], 2), dtype=np.float32)).to(device)
    n = cfg["heun"]
    dt = 1.0 / n
    for j in range(n):
        t = y.new_full((len(y), 1), j * dt)
        v = net(y, t, h)
        y = y + 0.5 * dt * (v + net(y + dt * v, t + dt, h))
    if not torch.isfinite(y).all():
        raise FloatingPointError("Nonfinite policy sample")
    return y.clamp(-1, 1).double().cpu().numpy() * p.ACTION_LIMIT


def pretrain(cfg, data, key, device, out, logger):
    net = train(
        cfg, _windows(data, cfg["H"]), None, seed("base", key), device, out, logger.callback("base")
    )
    preview(cfg, data, net, key, logger)
    write_json(out / "proposals.json", proposals(cfg, data, net, key))
    write_json(out / "handoffs.json", handoffs(cfg, data, net, key))


def preview(cfg, data, net, key, logger):
    x = data["x"][0, 0]
    _, xs, _ = deploy(net, cfg, x[None], len(data["x"][0]) - 1, seed("preview", key))
    logger.movie(
        "demonstration",
        {"Expert": data["x"][0], "Base": xs[0]},
        goal=data["goal"],
        dt=p.DT,
        **({"gate": cfg["gate"]} if "gate" in cfg else {}),
    )


def proposals(cfg, data, base, key):
    """Pair natural and perturbed prefixes. Each world model sees identical commands."""
    radius = cfg["train_pulse"]
    return proposal_banks(cfg, data, base, key, [radius])[radius]


def proposal_banks(cfg, data, base, key, radii):
    """Draw the FM commands and uniform unit-disk samples once per fit."""
    times = np.repeat(cfg["train_times"], cfg["draws"])
    rng = np.random.default_rng(seed("proposals", key))
    U = sample(base, data["x"][0, times], cfg, rng)[:, : cfg["K"]]
    banks = {radius: [] for radius in radii}
    for j, (t, u) in enumerate(zip(times, U, strict=True)):
        phi = rng.uniform(-np.pi, np.pi)
        fraction = np.sqrt(rng.random())
        direction = np.array([np.cos(phi), np.sin(phi)])
        for radius, result in banks.items():
            dv = radius * fraction * direction
            for label, offset in (("natural", np.zeros(2)), ("assisted", dv)):
                cmd = u + offset
                result.append(
                    dict(
                        id=len(result),
                        time=int(t),
                        draw=j % cfg["draws"],
                        condition=label,
                        prefix=np.clip(cmd, -p.ACTION_LIMIT, p.ACTION_LIMIT),
                        requested=cmd,
                    )
                )
    return banks


def _counted(model, cost):
    """Count solver work in one-step equivalents, including checks and failed restarts."""

    def count(f, field):
        def call(x, u):
            cost[field] += u.size // 2
            return f(x, u)

        return call

    return replace(
        model, step=count(model.step, "model_calls"), jac=count(model.jac, "derivative_calls")
    )


def make_label(cfg, data, model, spec, method, *, key):
    t = spec["time"]
    q = t + cfg["K"]
    b = cfg["B"]
    X, U = data["x"][0], data["u"][0]
    end = q + cfg["H"]
    extra = cfg["K"] if cfg.get("intermediate") else 0
    if not 0 < cfg["K"] <= b <= cfg["H"] or t < 0 or end + extra > len(U):
        raise ValueError("Invalid pushing horizon or incomplete correction window")
    if extra and b <= extra:
        raise ValueError("The second window must start inside the correction")
    geometry = cfg.get("geometry", "standard")
    if geometry != "standard" and method not in ("lift", "direct"):
        raise ValueError(f"{method} must use standard geometry")
    weights = pushing_state_weights(geometry, b, cfg["K"])
    ctrl = U[q : q + b]
    query = model.path(X[t], np.asarray(spec["prefix"]))[-1]
    anchor = model.path(X[t], U[t:q])[-1]
    nominal = model.path(anchor, ctrl)
    pred_ref = model.path(query, ctrl)
    target = nominal[-1]
    miss = model.distance(pred_ref[-1], target)
    cost = dict(model_calls=0, derivative_calls=0, solver_seconds=0.0)
    meta = dict(
        id=spec["id"],
        time=t,
        condition=spec["condition"],
        method=method,
        query=query,
        anchor=anchor,
        predicted_miss=miss,
        accepted=False,
        cost=cost,
    )
    if "geometry" in cfg:
        meta["geometry"] = geometry
    tol = cfg["solver"]["endpoint_tol"]
    # A multi-coordinate error can exceed tol in L2 yet be feasible in
    # L-infinity. Skip these for everyone before shooting tests its first start.
    feasible = inf(pred_ref[-1] / model.scale - target / model.scale) <= tol
    if miss <= tol or ("restarts" in cfg and feasible):
        return dict(meta, reason="no_drift")
    counted = _counted(model, cost)
    if method == "shooting":
        res = shoot(
            counted,
            query,
            target,
            ctrl,
            key=seed("pushing-shooting", key, spec["id"]),
            restarts=cfg["restarts"],
            lm_steps=cfg["lm_steps"],
            endpoint_tol=tol,
        )
    else:
        res = correct(
            counted,
            anchor,
            query,
            ctrl,
            method,
            options=Options(**cfg["solver"]),
            source=(X[t], U[t:q], np.asarray(spec["prefix"])),
            state_weights=weights,
            bounded_max_steps=cfg.get("bounded_max_steps") if method == "constrained" else None,
        )
    cost["solver_seconds"] = res.diagnostics["seconds"]
    meta.update(diagnostics={k: v for k, v in res.diagnostics.items() if k != "trace"})
    if not res.ok:
        return dict(meta, reason=res.reason)
    if res.u.shape != ctrl.shape or not np.isfinite(res.u).all():
        return dict(meta, reason="invalid_commands")
    if inf(res.u) > model.limit:
        return dict(meta, reason="bounds")
    corrected = model.path(query, res.u)
    final = corrected[-1]
    # Recheck the whole scaled state, including winding, after returning to
    # physical units. The physical screen is deliberately outside this gate.
    meta["endpoint_error"] = inf(final / model.scale - target / model.scale)
    if meta["endpoint_error"] > tol:
        return dict(meta, reason="endpoint")
    k = cfg["K"]
    meta["predicted_handoff_benefit"] = model.distance(pred_ref[k], nominal[k]) - model.distance(
        corrected[k], nominal[k]
    )
    error = model.distance(final, target)
    meta["predicted_end_error"] = error
    if error >= miss - 1e-10:
        return dict(meta, reason="no_improvement")
    # Validate both suffix endpoints with the same teacher. Both training arms
    # share this decision, including any rejection on the extra K commands.
    suffix = U[q + b : end + extra]
    original = cfg["H"] - b
    meta["suffix_numerical_error"] = None
    if len(suffix):
        realized = model.path(final, suffix)
        ideal = model.path(target, suffix)
        if original:
            follow = model.distance(realized[original], ideal[original])
            meta["suffix_numerical_error"] = follow
            if follow > cfg["suffix_tol"]:
                return dict(meta, reason="suffix")
        if extra:
            follow = model.distance(realized[-1], ideal[-1])
            meta["extended_suffix_error"] = follow
            if follow > cfg["suffix_tol"]:
                return dict(meta, reason="extended_suffix")
            # State after the first K corrected actions, before any physical audit.
            meta["replan_query"] = corrected[k]
    actions = np.vstack((res.u, suffix[:original])) if original else res.u
    return dict(meta, accepted=True, reason="ok", actions=actions)


def _pose_error(x, y):
    """Translation in metres and unsigned shortest rotation in radians, T only."""
    dx = x - y
    angle = dx[p.ANGLE]
    return np.array([np.linalg.norm(dx[2:4]), abs(np.arctan2(np.sin(angle), np.cos(angle)))])


_POSE_MEASURES = (("translation", "m"), ("rotation", "rad"))


def physical(cfg, data, model, spec, label):
    """Audit only, never filter on physical results."""
    truth = dynamics(p)
    t = label["time"]
    k, b = cfg["K"], cfg["B"]
    q = t + k
    ref = data["x"][0, q : q + b + 1]
    ctrl = data["u"][0, q : q + b]
    reached = truth.path(data["x"][0, t], np.asarray(spec["prefix"]))[-1]
    v = np.asarray(label["actions"])[:b] if label["accepted"] else ctrl
    pred = np.asarray(label["query"])
    summary, tracks = compare(model, truth, pred, reached, ref, ctrl, v, k)
    row = {
        key: label[key]
        for key in ("id", "time", "condition", "method", "accepted", "reason", "predicted_miss")
    }
    row.update(
        summary,
        **label.get("cost", {}),
        restarts_attempted=label.get("diagnostics", {}).get("restarts_attempted"),
        selected_restart=label.get("diagnostics", {}).get("selected_restart"),
        helped=bool(summary["end_benefit"] > 1e-10),
        improved_at_k=bool(summary["handoff_benefit"] > 1e-10),
        contact=bool(p.contact(ref).any()),
        object_error_m=float(np.linalg.norm(tracks["Realized"][-1, 2:4] - ref[-1, 2:4])),
        angular_error_rad=abs(truth.residual(tracks["Realized"][-1], ref[-1])[p.ANGLE]),
        predicted_end_error=label.get("predicted_end_error"),
    )
    # A full-state improvement can come entirely from pusher motion.
    for stage, i in (("handoff", k), ("end", b)):
        real = tracks["Realized"][i]
        gain = _pose_error(tracks["Unchanged"][i], ref[i]) - _pose_error(real, ref[i])
        forecast = _pose_error(tracks["Predicted"][i], real)
        for j, (name, unit) in enumerate(_POSE_MEASURES):
            row[f"{stage}_{name}_benefit_{unit}"] = gain[j]
            row[f"{stage}_{name}_prediction_error_{unit}"] = forecast[j]
            if label["accepted"]:
                row[f"accepted_{stage}_{name}_benefit_{unit}"] = gain[j]
    if label["accepted"]:
        row.update(derivative_error(model, truth, reached, v))
        row["predicted_handoff_benefit"] = label["predicted_handoff_benefit"]
        row["predicted_end_benefit"] = label["predicted_miss"] - label["predicted_end_error"]
        for stage in ("handoff", "end"):
            for metric in ("response_error", "prediction_error", "benefit"):
                field = f"{stage}_{metric}"
                row["accepted_" + field] = row[field]
        row["accepted_helped"] = row["helped"]
        row["accepted_helped_at_k"] = row["improved_at_k"]
    return row


def _show_correction(cfg, data, model, spec, label, logger, *, shooting=None):
    """Include the entire learner prefix and unchanged suffix for context."""
    truth = dynamics(p)
    t = spec["time"]
    q = t + cfg["K"]
    end = q + cfg["H"]
    start = data["x"][0, t]
    original = data["u"][0, q:end]
    commands = np.vstack((spec["prefix"], label.get("actions", original)))
    unchanged = np.vstack((spec["prefix"], original))
    tracks = dict(Expert=data["x"][0, t : end + 1], Unchanged=truth.path(start, unchanged))
    status = "accepted" if label["accepted"] else "unchanged-fallback"
    if shooting is None:
        tracks.update(Predicted=model.path(start, commands), Realized=truth.path(start, commands))
        name = f"{label['method']}-{status}-id{spec['id']}"
        comparison = ("Predicted", "Realized")
    else:
        tracks.update(
            PATCH=truth.path(start, commands),
            Shooting=truth.path(start, np.vstack((spec["prefix"], shooting["actions"]))),
        )
        name = f"shooting-shared-correction-id{spec['id']}"
        comparison = None
    k, b = cfg["K"], cfg["B"]
    block = "Correction" if label["accepted"] else "Unchanged"
    phases = (
        ["Learner prefix"] * k + ["Prefix end"] + [block] * b + ["Expert suffix"] * (cfg["H"] - b)
    )
    phases[2 * k] = f"{block} · replan point"
    phases[k + b] = f"{block} end" + (" · replan point" if k == b else "")
    logger.movie(
        name,
        tracks,
        goal=data["goal"],
        dt=p.DT,
        comparison=comparison,
        phases=phases,
        **({"gate": cfg["gate"]} if "gate" in cfg else {}),
    )


def teachers(cfg, data, model, bank, out, logger, *, key):
    journal = Journal(out / "candidates.jsonl")
    labels = {m: {} for m in ("lift", "fixed", "direct")}
    if "restarts" in cfg:
        labels["shooting"] = {}
    audits = []
    restarts = []
    clips = {}
    for s in bank:
        for method, by_id in labels.items():
            label = journal.get(
                f"{method}-{s['id']}", partial(make_label, cfg, data, model, s, method, key=key)
            )
            if label["id"] != s["id"] or label["method"] != method:
                raise ValueError("Inconsistent candidate journal")
            diag = label.get("diagnostics", {})
            for attempt in diag.get("restart_log", []):
                restarts.append(
                    dict(
                        id=s["id"],
                        condition=s["condition"],
                        time=s["time"],
                        key=diag["key"],
                        selected=attempt["restart"] == diag["selected_restart"],
                        label_accepted=label["accepted"],
                        **attempt,
                    )
                )
            if label["accepted"]:
                by_id[s["id"]] = label
            row = physical(cfg, data, model, s, label)
            audits.append(row)
            rank = (not label["accepted"], not row["contact"], abs(s["time"] - 26), s["id"])
            if method not in clips or rank < clips[method][0]:
                clips[method] = (rank, s, label)
        if (s["id"] + 1) % 10 == 0 or s["id"] == len(bank) - 1:
            print(f"  {s['id'] + 1}/{len(bank)} pushing proposals", flush=True)
            logger.metrics(
                "progress", dict(proposals=s["id"] + 1, **{k: len(v) for k, v in labels.items()})
            )
    for _, spec, label in clips.values():
        _show_correction(cfg, data, model, spec, label, logger)
    write_csv(out / "physical.csv", audits)
    rejection_counts(audits, out, logger)
    columns = [
        *(
            f"{prefix}{stage}_{name}_{measure}_{unit}"
            for stage in ("handoff", "end")
            for name, unit in _POSE_MEASURES
            for prefix, measure in (
                ("", "benefit"),
                ("accepted_", "benefit"),
                ("", "prediction_error"),
            )
        ),
        "accepted",
        "helped",
        "improved_at_k",
        "accepted_helped",
        "accepted_helped_at_k",
        "accepted_handoff_response_error",
        "accepted_end_response_error",
        "accepted_handoff_prediction_error",
        "accepted_end_prediction_error",
        "accepted_handoff_benefit",
        "accepted_end_benefit",
        "object_jac_error",
        "object_jac_relative",
        "predicted_handoff_benefit",
        "predicted_end_benefit",
        "query_error",
        "end_prediction_error",
        "end_response_error",
        "end_error",
        "handoff_benefit",
        "end_benefit",
        "object_error_m",
        "angular_error_rad",
        "jac_error",
        "jac_relative",
        "solver_seconds",
        "model_calls",
        "derivative_calls",
        "restarts_attempted",
    ]
    rows = list(aggregated(audits, ["method", "condition"], columns))
    write_csv(out / "summary.csv", rows)
    write_csv(
        out / "by-contact.csv", aggregated(audits, ["method", "condition", "contact"], columns)
    )
    common = set(labels["direct"]) & set(labels["lift"])
    write_csv(
        out / "paired.csv",
        aggregated(
            [r for r in audits if r["id"] in common and r["method"] in ("direct", "lift")],
            ["method", "condition"],
            columns,
        ),
    )
    for row in rows:
        logger.metrics(f"correction/{row['method']}/{row['condition']}", row)
    if "shooting" in labels:
        common = set(shared_ids(labels, cfg["B"]))
        if common:
            contact = {r["id"]: r["contact"] for r in audits if r["method"] == "lift"}
            spec = min(
                (s for s in bank if s["id"] in common),
                key=lambda s: (not contact[s["id"]], abs(s["time"] - 26), s["id"]),
            )
            i = spec["id"]
            _show_correction(
                cfg, data, model, spec, labels["lift"][i], logger, shooting=labels["shooting"][i]
            )
        write_csv(out / "restarts.csv", restarts)
        write_csv(
            out / "shooting-paired.csv",
            aggregated(
                [r for r in audits if r["id"] in common and r["method"] in ("shooting", "lift")],
                ["method", "condition"],
                columns,
            ),
        )
        comparisons = list(teacher_comparison(audits))
        write_csv(out / "teacher-comparison.csv", comparisons)
        for r in comparisons:
            logger.metrics(f"comparison/teacher/{r['pool']}/{r['condition']}", r)
    return labels


def cohorts(cfg, data, labels):
    """Give each added example exactly the source and frequency of its control."""
    x, u = _windows(data, cfg["H"])
    common = sorted(set(labels["direct"]) & set(labels["lift"]))
    shared = shared_ids(labels, cfg["B"]) if "shooting" in labels else None

    def pairs(method, ids, control=None):
        if not ids:
            return None
        rows = [labels[method][i] for i in ids]
        q = [r["time"] + cfg["K"] for r in rows]
        return (
            x[q] if control == "dup" else np.stack([r["query"] for r in rows]),
            u[q] if control else np.stack([r["actions"] for r in rows]),
        )

    ids = sorted(labels["lift"])
    yield "Continued BC", None, []
    yield "Duplication", pairs("lift", ids, "dup"), ids
    yield "Copied", pairs("lift", ids, "copy"), ids
    for m, name in (("fixed", "Fixed"), ("direct", "Direct"), ("lift", "ReCHUNK")):
        keys = sorted(labels[m])
        yield name, pairs(m, keys), keys
    yield "Paired direct", pairs("direct", common), common
    yield "Paired lift", pairs("lift", common), common
    if shared is not None:
        keys = sorted(labels["shooting"])
        yield "Shooting", pairs("shooting", keys), keys
        yield "Matched PATCH", pairs("lift", shared), shared
        yield "Matched shooting", pairs("shooting", shared), shared


def deploy(policy, cfg, initial, steps, key):
    """Closed loop without access to the world model or future states."""
    x = initial
    states = [x]
    actions = []
    rng = np.random.default_rng(key)
    for t in range(0, steps, cfg["K"]):
        U = sample(policy, x, cfg, rng)
        for u in U[:, : min(cfg["K"], steps - t)].swapaxes(0, 1):
            x = p.exact_step(x, u)
            states.append(x)
            actions.append(u)
    return initial, np.stack(states, axis=1), np.stack(actions, axis=1)


def handoffs(cfg, data, base, key):
    """Fixed test grid and fresh learner proposals, isolated from teacher labels."""
    x, u = data["x"][0], data["u"][0]
    k = cfg["K"]
    groups = [
        (
            "nominal",
            0,
            [
                dict(type="nominal", phase="reset", draw=i, state=x[0], prefix=np.empty((0, 2)))
                for i in range(cfg["repeats"])
            ],
        )
    ]
    for phase, t in cfg["phases"].items():
        nominal = u[t : t + k]
        rows = []
        for dx in cfg["offsets"]:
            for dy in cfg.get("offsets_y", cfg["offsets"]):
                command = np.clip(nominal + [dx, dy], -p.ACTION_LIMIT, p.ACTION_LIMIT)
                reached = dynamics(p).path(x[t], command)[-1]
                for i in range(cfg["repeats"]):
                    rows.append(
                        dict(
                            type="controlled",
                            phase=phase,
                            draw=i,
                            dx=dx,
                            dy=dy,
                            prefix=command,
                            state=reached,
                        )
                    )
        if "offsets_y" in cfg and 0 not in cfg["offsets_y"]:
            # Keep zero disturbance outside the fresh confirmation grid.
            reached = dynamics(p).path(x[t], nominal)[-1]
            rows.extend(
                {
                    "type": "zero",
                    "phase": phase,
                    "draw": i,
                    "dx": 0,
                    "dy": 0,
                    "prefix": nominal,
                    "state": reached,
                }
                for i in range(cfg["repeats"])
            )
        natural = sample(
            base,
            np.repeat(x[t : t + 1], cfg["repeats"], axis=0),
            cfg,
            np.random.default_rng(seed("heldout", phase, key)),
        )
        for i, commands in enumerate(natural):
            reached = dynamics(p).path(x[t], commands[:k])[-1]
            rows.append(
                dict(type="natural", phase=phase, draw=i, prefix=commands[:k], state=reached)
            )
        groups.append((phase, t + k, rows))
    return groups


def evaluate(cfg, data, network, key, policy, groups, out):
    goal = data["goal"]
    result = []
    examples = {}
    for j, (phase, q, rows) in enumerate(groups):
        initial = np.stack([r["state"] for r in rows])
        _, x, u = deploy(
            network, cfg, initial, len(data["x"][0]) - 1 - q, seed(key, "deploy", phase)
        )
        with atomic(out / f"eval-{j}.npz") as tmp:
            np.savez_compressed(tmp, x=x, u=u, goal=goal)
        err = p.goal_error(x, goal)
        ok = err <= 1
        for i, r in enumerate(rows):
            meta = {k: v for k, v in r.items() if k not in ("prefix", "state")}
            delta = dynamics(p).residual(initial[i], data["x"][0, q])
            result.append(
                dict(
                    meta,
                    policy=policy,
                    group=j,
                    row=i,
                    handoff_step=q,
                    success=bool(ok[i].any()),
                    final_success=bool(ok[i, -1]),
                    min_goal_error=err[i].min(),
                    first_success=int(np.argmax(ok[i])) if ok[i].any() else None,
                    attained_error=float(np.linalg.norm(delta)),
                    object_displacement_m=float(np.linalg.norm(delta[2:4] * p.STATE_SCALE[2:4])),
                    object_velocity_change=float(np.linalg.norm(delta[5:7] * p.STATE_SCALE[5:7])),
                )
            )
        # Fixed examples, chosen before scoring: reset, and largest positive
        # y pulse with zero x, first draw, at each handoff phase.
        idx = (
            0
            if j == 0
            else next(
                i
                for i, r in enumerate(rows)
                if r.get("dx") == 0 and r.get("dy") == max(cfg.get("offsets_y", cfg["offsets"]))
            )
        )
        examples[phase] = (q, x[idx])
    return result, examples


def run(cfg, data, model, key, device, out, logger):
    from .playback import recovery_map

    parent, base = load(cfg, out.parent / "base" / "policy.pt", device)
    bank = read_json(out.parent / "base" / "proposals.json")
    write_json(out / "proposals.json", bank)
    labels = teachers(cfg, data, model, bank, out, logger, key=key)
    groups = read_json(out.parent / "base" / "handoffs.json")
    write_json(out / "handoffs.json", groups)
    results = []
    policies = []
    clips = {}

    def score(name, net, directory, ids, fallback):
        rows, examples = evaluate(cfg, data, net, key, name, groups, directory)
        clips[name] = examples
        for r in rows:
            r.update(fallback=fallback, distinct_labels=len(ids))
        results.extend(rows)
        metrics = dict(policy=name, distinct_labels=len(ids), fallback=fallback)
        for tag in ("nominal", "natural", "controlled"):
            group = [r for r in rows if r["type"] == tag]
            metrics[tag + "_trials"] = len(group)
            for k in ("success", "min_goal_error", "final_success"):
                metrics[tag + "_" + k] = float(np.mean([r[k] for r in group]))
        metrics["zero_success"] = float(
            np.mean([r["success"] for r in rows if r.get("dx") == r.get("dy") == 0])
        )
        policies.append(metrics)
        logger.metrics("policy/" + name, metrics)

    score("Base", base, out, [], False)
    for name, pairs, ids in cohorts(cfg, data, labels):
        dest = out / "students" / name.lower().replace(" ", "-")
        dest.mkdir(exist_ok=True, parents=True)
        fallback = name != "Continued BC" and pairs is None
        write_json(dest / "cohort.json", dict(policy=name, ids=ids, fallback=fallback))
        policy = train(
            cfg,
            _windows(data, cfg["H"]),
            pairs,
            seed("post", key),
            device,
            dest,
            logger.callback("post/" + name),
            parent,
        )
        score(name, policy, dest, ids, fallback)
        print(
            f"  {name} · {len(ids)} added rows" + (" · BC fallback" if fallback else ""), flush=True
        )
    write_csv(out / "evaluation.csv", results)
    write_csv(out / "policy.csv", policies)
    if "shooting" in labels:
        comparisons = list(policy_comparison(results))
        write_csv(out / "policy-comparison.csv", comparisons)
        for r in comparisons:
            logger.metrics(f"comparison/policy/{r['pool']}/{r['type']}", r)
    write_csv(
        out / "by-phase.csv",
        aggregated(
            results,
            ["policy", "type", "phase"],
            ["success", "final_success", "min_goal_error", "attained_error", "first_success"],
        ),
    )
    fallback = {m["policy"] for m in policies if m["fallback"]}
    panels = {"recovery": ("Base", "Direct", "ReCHUNK")}
    if "shooting" in labels:
        for pool, names in POLICY_PAIRS.items():
            panels[f"shooting-{pool}"] = ("Continued BC", *names)
    for j, phase in enumerate(clips["Base"]):
        q = clips["Base"][phase][0]
        for panel, names in panels.items():
            tracks = dict(Expert=data["x"][0, q:])
            for m in names:
                label = "PATCH" if m == "ReCHUNK" and panel != "recovery" else m
                tracks[label + (" (BC)" if m in fallback else "")] = clips[m][phase][1]
            logger.movie(f"{panel}-{j}", tracks, goal=data["goal"], dt=p.DT)
    png, _ = recovery_map(out / "recovery", [r for r in results if r["type"] == "controlled"])
    logger.figure("recovery", png)
