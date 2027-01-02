"""Generate once per frozen proposal. Preserve failures and native transfer diagnostics."""

from collections import Counter

import numpy as np

from rechunk.artifacts import Journal
from rechunk.io import digest, read_json, seed, write_csv, write_json, write_text

from . import study_policy as policy
from .study_data import B, K, gripper_shift, native
from .study_protocol import FAMILIES
from .study_teacher import solve

METHODS = [method for group in FAMILIES.values() for method in group]


def physical(m, ref, dyn, t, prefix, actions):
    """Native errors after K and B commands from a common disturbed prefix."""
    d = native(m, ref, t)
    for u in prefix:
        policy.native_step(m, d, u)
    errors = {}
    q = t + K
    for j, u in enumerate(actions, 1):
        policy.native_step(m, d, u)
        if j in (K, B):
            goal = native(m, ref, q + j)
            error = dyn.residual(dyn.encode(d), dyn.encode(goal))
            # Exclude solver history in the physical diagnostic.
            errors[f"state_{j}"] = np.linalg.norm(error[:38])
            errors[f"cube_mm_{j}"] = 1000 * np.linalg.norm(d.qpos[9:12] - goal.qpos[9:12])
            errors[f"grasp_{j}"] = bool(policy.finger_contacts(m, d).all())
    return errors


def attempt(m, ref, dyn, row, methods, settings, *, fixed_gripper=False):
    if fixed_gripper:
        from .study_teacher import solve_fixed as solver
    else:
        solver = solve
    t, q = row["t"], row["q"]
    prefix = np.asarray(row["prefix"])
    expert = ref["u"][q : q + B]
    x = dyn.encode(native(m, ref, t))
    key = seed("panda-teacher", row["id"])
    results = {}
    ordinary = None
    for method in methods:
        result = solver(
            dyn, x, ref["u"][t:q], prefix, expert, method, key, settings, ordinary=ordinary
        )
        if method == "lift":
            ordinary = result
        transfer = None
        if result.ok:
            u = result.u
            if u.shape != (B, 8) or not np.all(np.abs(u) <= 1):
                raise ValueError("Invalid accepted Panda commands")
            if fixed_gripper and not np.array_equal(u[:, 7], expert[:, 7]):
                raise ValueError("Correction changed the fixed finger schedule")
            goal = dyn.path(x, ref["u"][t : q + B])[-1]
            terminal = dyn.path(x, np.vstack((prefix, u)))[-1]
            residual = np.max(np.abs(dyn.residual(terminal, goal)))
            if not np.isfinite(residual) or residual > settings["solver"]["endpoint_tol"]:
                raise ValueError("Independent endpoint replay failed")
            transfer = physical(m, ref, dyn, t, prefix, u)
        results[method] = dict(
            ok=result.ok,
            reason=result.reason,
            u=result.u,
            diagnostics=result.diagnostics,
            native=transfer,
        )
    return dict(proposal=digest(row), results=results)


def _bank(root, cfg, fit):
    stage = "inputs" if "fixed_source" in cfg else "base"
    return read_json(root / f"{stage}/s{fit}/proposals.json")


def generate(root, cfg, task, out, log, m, ref, dyn, *, candidate=attempt):
    bank = _bank(root, cfg, task["fit"])
    rows = bank[task["shard"] :: cfg["shards"]]
    methods = FAMILIES[task["family"]]
    journal = Journal(out / "candidates.jsonl")
    for row in rows:
        record = journal.get(
            row["id"], lambda row=row: candidate(m, ref, dyn, row, methods, cfg["teacher"])
        )
        if record["proposal"] != digest(row):
            raise ValueError("Changed Panda proposal")
        print(row["id"], {k: v["reason"] for k, v in record["results"].items()}, flush=True)
    for method in methods:
        group = [r["results"][method] for r in journal.rows.values()]
        log.metrics(
            method,
            dict(
                attempts=len(group),
                accepted=sum(c["ok"] for c in group),
                seconds=sum(c["diagnostics"]["seconds"] for c in group),
            ),
        )


def bank_from_shards(root, cfg, fit):
    """The same complete set of proposals must be present in every method."""
    bank = _bank(root, cfg, fit)
    by_id = {row["id"]: row for row in bank}
    if not bank or len(by_id) != len(bank):
        raise ValueError("Empty or duplicated proposal IDs")
    results = {k: {} for k in by_id}
    for family, methods in FAMILIES.items():
        for i in range(cfg["shards"]):
            path = root / f"teacher/s{fit}/{family}/{i}/candidates.jsonl"
            # Completed inputs are read-only, including on shared storage.
            records = read_records(path)
            expected = {r["id"] for r in bank[i :: cfg["shards"]]}
            if records.keys() != expected:
                raise ValueError(f"Unpaired proposal IDs in {path}")
            for k, record in records.items():
                if record["proposal"] != digest(by_id[k]) or set(record["results"]) != set(methods):
                    raise ValueError("Teacher solved a different proposal or method")
                results[k].update(record["results"])
    return [dict(row, results=results[row["id"]]) for row in bank]


def read_records(path):
    import json

    records = {}
    with path.open() as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["id"] in records or digest(entry["value"]) != entry["hash"]:
                raise ValueError(f"Corrupted journal {path}")
            records[entry["id"]] = entry["value"]
    return records


def collect(root, cfg, out, log):
    stats = []
    for fit in cfg["seeds"]:
        bank = bank_from_shards(root, cfg, fit)
        write_json(out / f"s{fit}.json", bank)
        for r in bank:
            for method, c in r["results"].items():
                d = c["diagnostics"]
                gains = {}
                if c["ok"]:
                    gains = {
                        f"gain_{k}": r["unchanged"][k] - v
                        for k, v in c["native"].items()
                        if not k.startswith("grasp")
                    }
                stats.append(
                    dict(
                        fit=fit,
                        id=r["id"],
                        phase=r["phase"],
                        kind=r["kind"],
                        method=method,
                        accepted=c["ok"],
                        reason=c["reason"],
                        shift_mm=r["shift_mm"],
                        **gains,
                        **{
                            k: d.get(k)
                            for k in [
                                "eligible",
                                "initial_error",
                                "endpoint_error",
                                "rank",
                                "bounded_attempted",
                                "model_calls",
                                "derivative_calls",
                                "seconds",
                            ]
                        },
                    )
                )
    write_csv(out / "attempts.csv", stats)
    lines = [
        "## Corrective labels by phase",
        "",
        "Each method saw the same proposals. Gains are native errors without correction minus errors with correction on accepted proposals only. Positive values indicate improvement. The physical diagnostic excludes the solver warm start. No label was selected using its native gain.",
        "",
        "| Phase | Method | Accepted / attempted | State gain at K | State gain at B | Rejections |",
        "|---|---|---:|---:|---:|---|",
    ]
    for phase in cfg["train_times"]:
        for method in METHODS:
            rows = [r for r in stats if r["phase"] == phase and r["method"] == method]
            accepted = [r for r in rows if r["accepted"]]
            reasons = Counter(r["reason"] for r in rows if not r["accepted"])
            metrics = dict(
                attempts=len(rows),
                accepted=len(accepted),
                yield_rate=len(accepted) / len(rows),
                solver_seconds=sum(r["seconds"] for r in rows),
            )
            gains = []
            for h in (K, B):
                key = f"gain_state_{h}"
                if accepted:
                    metrics[key] = np.mean([r[key] for r in accepted])
                gains.append(f"{metrics[key]:.4g}" if accepted else "—")
            log.metrics(f"labels/{phase}/{method}", metrics)
            text = ", ".join(f"{r} ({n})" for r, n in sorted(reasons.items()))
            lines.append(
                f"| {phase} | {method} | {len(accepted)} / {len(rows)} | {gains[0]} | {gains[1]} | {text or '—'} |"
            )
    write_text(out / "yield.md", "\n".join(lines) + "\n")


def prepare(m, ref, fit, net, cfg):
    """Pair a native, observed handoff with each independently solved MJX label."""
    from .mjx_backend import Chart
    from .study_data import proposals

    bank = list(proposals(m, ref, net, fit, cfg))
    if cfg["profile"] == "smoke":
        t = 40
        prefix = ref["u"][t : t + K].copy()
        prefix[:, 0] += 0.02
        bank.append(
            dict(
                id=f"s{fit}-fixture",
                phase="approach",
                kind="fixture",
                t=t,
                q=t + K,
                requested_mm=None,
                prefix=prefix,
            )
        )
    # Physical scoring needs only the NumPy chart. The base worker must not
    # create a JAX runtime alongside CUDA.
    chart = Chart(m, native(m, ref, 0))
    return [observe(m, ref, chart, row) for row in bank]


def observe(m, ref, chart, row):
    """Measure a proposal and its uncorrected baseline using its actual prefix."""
    t, q, u = row["t"], row["q"], row["prefix"]
    state = policy.make_handoff(m, ref, t, u)
    return dict(
        row,
        state=state,
        obs=policy.observation(ref, q, state),
        shift_mm=gripper_shift(m, ref, q, state),
        unchanged=physical(m, ref, chart, t, u, ref["u"][q : q + B]),
    )
