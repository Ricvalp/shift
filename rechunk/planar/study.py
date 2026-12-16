"""Preset cases, numerical solves and independent physical replay of every candidate."""

from collections import Counter

import numpy as np

from rechunk.geometry import Options, solve
from rechunk.io import digest, read_json, write_csv, write_json, write_text

from .plant import Plant, clearance, reference, route

METHODS = ("unchanged", "direct", "fixed", "lift")
ROWS = (0, 1, 4, 5, 8, 9)  # eliminate only goal copies from the full residual


def validate(cfg):
    if (cfg["K"], cfg["B"], cfg["H"], cfg["steps"]) != (4, 8, 16, 160):
        raise ValueError("the phase-one reaching design fixes K=4, B=8, H=16, T=160")
    if not (0 < cfg["hold"] < cfg["steps"] and (cfg["steps"] - cfg["hold"]) % 2 == 0):
        raise ValueError("two equal legs and a positive terminal hold required")
    if set(cfg["phases"]) != {"approach", "turn"} or len(cfg["pulses"]) != len(set(cfg["pulses"])):
        raise ValueError("two named phases and unique pulse sizes required")
    if not {0.25, 0.5, 1.0}.issubset(cfg["pulses"]) or min(cfg["pulses"]) <= 0:
        raise ValueError("invalid force pulses")
    for t in cfg["phases"].values():
        if type(t) is not int or t < 1 or t + cfg["K"] + cfg["H"] > cfg["steps"]:
            raise ValueError("prefix must allow real history and a complete suffix")
    if cfg["phases"]["turn"] + cfg["K"] != (cfg["steps"] - cfg["hold"]) // 2:
        raise ValueError("turn handoff must be at the waypoint")
    if (cfg["dt"], cfg["disk_radius_m"], cfg["force_limit"]) != (0.05, 0.25, 4.0):
        raise ValueError("incorrect plant parameters")
    for key in ("position_scale_m", "force_scale", "arrival_offset_m", "suffix_tolerance"):
        if not (np.isfinite(cfg[key]) and cfg[key] > 0):
            raise ValueError(f"{key} must be positive")
    w = np.asarray(cfg["stage_diagonal_before_dividing_by_B"])
    if w.shape != (12,) or not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("need 12 positive diagonal weights")
    grid = cfg["homotopy_grid"]
    if grid[0] != 0 or grid[-1] != 1 or not np.all(np.diff(grid) > 0):
        raise ValueError("invalid homotopy grid")
    if sum(is_figure(cfg, case) for case in cases(cfg)) != 1:
        raise ValueError("predeclared figure example must match exactly one pulse")
    options(cfg)


def options(cfg):
    opt = Options(**cfg["solver"])
    return opt.strict() if cfg["strict"] else opt


def plant_from(cfg, affine=False):
    return Plant(cfg["dt"], 0 if affine else 0.4, cfg["position_scale_m"], cfg["force_scale"])


def cases(cfg):
    for name in ("upper", "lower"):
        for phase in ("approach", "turn"):
            t = cfg["phases"][phase]
            pulses = [[0.0, 0.0]]
            for a in cfg["pulses"]:
                pulses.extend([[a, 0.0], [-a, 0.0], [0.0, a], [0.0, -a]])
            for i, pulse in enumerate(pulses):
                yield dict(
                    case=f"{name}-{phase}-{i:02}",
                    demo=name,
                    phase=phase,
                    t=t,
                    pulse=pulse,
                    arrival=0,
                )
        for sign in (-1, 1):
            yield dict(
                case=f"{name}-arrival-{sign:+d}",
                demo=name,
                phase="turn",
                t=cfg["phases"]["turn"],
                pulse=None,
                arrival=sign,
            )


def is_figure(cfg, case):
    fig = cfg["figure"]
    return (
        not case["arrival"]
        and case["demo"] == fig["route"]
        and case["phase"] == fig["phase"]
        and case["pulse"] == fig["pulse"]
    )


def prefix(cfg, plant, ref, case):
    t = case["t"]
    q = t + cfg["K"]
    h = ref["h"]
    desired = None
    if case["arrival"]:
        desired = h[t : q + 1, 4:6].copy()
        desired[-2] = desired[-1] - np.array([case["arrival"] * cfg["arrival_offset_m"], 0.0])
        attempted = plant.inverse(h[t, :2], desired)
    else:
        attempted = ref["forces"][t:q] + np.array(case["pulse"])
    limit = cfg["force_limit"]
    applied = np.clip(attempted, -limit, limit)
    actual = plant.rollout(h[t], applied)
    checks = clearance(actual[:, 4:6], cfg["disk_radius_m"])
    checks.update(
        saturated=bool(np.any(applied != attempted)),
        position_m=actual[-1, 4:6],
        velocity_m_s=(actual[-1, 4:6] - actual[-1, :2]) / plant.dt,
        last_force=applied[-1],
        position_offset_m=actual[-1, 4:6] - h[q, 4:6],
    )
    reasons = ["collision"] if checks["collision"] else []
    if desired is not None:
        checks["reconstruction_error_m"] = float(np.max(np.abs(actual[:, 4:6] - desired)))
        if checks["saturated"] or checks["reconstruction_error_m"] > cfg["demo_replay_tol_m"]:
            reasons.append("arrival_reconstruction")
    return dict(
        attempted=attempted,
        applied=applied,
        desired=desired,
        h=actual,
        checks=checks,
        failures=reasons,
    )


def teacher(cfg, plant, ref, t, p, method, affine=False):
    K, B = cfg["K"], cfg["B"]
    q, a = t + K, ref["forces"]
    limit = cfg["force_limit"] / plant.force_scale
    return solve(
        plant.torch_step,
        ref["h"][t] / plant.history_scale,
        a[t:q] / plant.force_scale,
        p / plant.force_scale,
        a[q : q + B] / plant.force_scale,
        method,
        rows=ROWS,
        options=options(cfg),
        bounds=None if affine else (-limit, limit),
        weights=np.asarray(cfg["stage_diagonal_before_dividing_by_B"]) / B,
        grid=cfg["homotopy_grid"] if method != "direct" else None,
    )


def replay(cfg, plant, ref, t, p, u):
    """Continue the actual endpoint with recorded forces through the end of the task."""
    K, B, H = cfg["K"], cfg["B"], cfg["H"]
    q = t + K
    actions = ref["forces"].copy()
    actions[t:q] = p
    actions[q : q + B] = u
    h = plant.rollout(ref["h"][t], actions[t:])
    full = np.vstack((ref["h"][:t], h))
    positions = full[:, 4:6]
    checks = clearance(positions, cfg["disk_radius_m"])
    checks.update(route(positions, checks["collision"]))
    ref_h = ref["h"]
    diff = full[q : q + H + 1] - ref_h[q : q + H + 1]
    errors = np.max(np.abs(diff / plant.history_scale), axis=1)
    goal = ref_h[q, 6:8]
    d_goal = np.linalg.norm(positions[q : q + B + 1] - goal, axis=1)
    d_expert = np.linalg.norm(diff[:, 4:6], axis=1)
    checks.update(
        query_error=errors[0],
        error_K=errors[K],
        endpoint_error=errors[B],
        endpoint_residual=diff[B],
        suffix_error=np.max(errors[B + 1 :]),
        distance_recovered_K_m=d_expert[0] - d_expert[K],
        goal_progress_K_m=d_goal[0] - d_goal[K],
        position_error_K_m=d_expert[K],
        position_error_B_m=d_expert[B],
        speed_error_K_m_s=np.linalg.norm(diff[K, 4:6] - diff[K, :2]) / plant.dt,
        effort_B=float(plant.dt * np.sum(u**2)),
        change_effort_B=float(plant.dt * np.sum((u - ref["forces"][q : q + B]) ** 2)),
        peak_force=float(np.max(np.abs(actions))),
    )
    physical = []
    if checks["collision"]:
        physical.append("collision")
    if checks["peak_force"] > cfg["force_limit"]:
        physical.append("bounds")
    requirements = physical.copy()
    if errors[B] > options(cfg).endpoint_tol or not np.array_equal(u[-1], ref["forces"][q + B - 1]):
        requirements.append("endpoint")
    if checks["suffix_error"] > cfg["suffix_tolerance"]:
        requirements.append("suffix")
    checks.update(safe=not physical, feasible=not requirements)
    return dict(p=p, u=u, h=full, checks=checks, failures=requirements)


def measure(cfg, plant, ref, case):
    t, K, B = case["t"], cfg["K"], cfg["B"]
    q = t + K
    proposal = prefix(cfg, plant, ref, case)
    pe, ue = ref["forces"][t:q], ref["forces"][q : q + B]

    def physical_u(normalized):
        # Convert the structural command exactly, even with a nonunit scale.
        if not np.array_equal(normalized[-1], ue[-1] / plant.force_scale):
            raise ValueError("solver changed the final command")
        u = normalized * plant.force_scale
        u[-1] = ue[-1]
        return u

    p = proposal["applied"]
    records = {}
    for method in METHODS:
        reasons = []
        data = dict(samples=[], solver=None, final=None)
        if not ref["valid"]:
            reasons.append("invalid_demo")
        if proposal["failures"]:
            reasons.extend(proposal["failures"])
        u = None
        if not reasons:
            if method == "unchanged":
                u = ue
            else:
                result = teacher(cfg, plant, ref, t, p, method)
                data["solver"] = result.diagnostics
                if result.ok:
                    u = physical_u(result.u)
                else:
                    reasons.append(result.reason)
                for sample in result.samples:
                    s = sample["s"]
                    ps = p if s == 1 else pe + s * (p - pe)
                    us = physical_u(sample["u"])
                    data["samples"].append(
                        dict(
                            s=s,
                            normalized_error=sample["endpoint_error"],
                            objective=sample["objective"],
                            **replay(cfg, plant, ref, t, ps, us),
                        )
                    )
        if u is not None:
            data["final"] = replay(cfg, plant, ref, t, p, u)
            reasons.extend(data["final"]["failures"])
        data["failures"] = reasons
        records[method] = data
    return dict(**case, q=q, proposal=proposal, methods=records)


def affine_check(cfg):
    """Rebuild the demonstration for the affine dynamics before solving."""
    plant = plant_from(cfg, affine=True)
    spec = next(c for c in cases(cfg) if is_figure(cfg, c))
    ref = reference(cfg, plant, spec["demo"])
    p = prefix(cfg, plant, ref, spec)
    results = {
        method: teacher(cfg, plant, ref, spec["t"], p["applied"], method, affine=True)
        for method in ("direct", "lift")
    }
    diff = None
    if all(r.ok for r in results.values()):
        diff = float(plant.force_scale * np.max(np.abs(results["lift"].u - results["direct"].u)))
    return dict(
        case=spec,
        demo=ref["checks"],
        demo_valid=ref["valid"],
        prefix=p,
        diagnostics={key: result.diagnostics for key, result in results.items()},
        normalized_commands={key: result.u for key, result in results.items()},
        difference_inf=diff,
        tolerance=cfg["affine_agreement_tolerance"],
        passed=bool(
            ref["valid"]
            and not p["checks"]["saturated"]
            and diff is not None
            and diff <= cfg["affine_agreement_tolerance"]
        ),
    )


def attempt_rows(case):
    for method, result in case["methods"].items():
        solver = result["solver"] or {}
        checks = result["final"]["checks"] if result["final"] else {}
        row = dict(
            case=case["case"],
            reference=case["demo"],
            phase=case["phase"],
            t=case["t"],
            arrival=case["arrival"],
            pulse=case["pulse"],
            method=method,
            solver_ok=solver.get("ok"),
            physical_safe=checks.get("safe"),
            passed=not result["failures"],
            reasons=result["failures"],
            seconds=solver.get("seconds"),
            rank=solver.get("rank"),
            nullity=solver.get("nullity"),
            derivative_calls=solver.get("derivative_calls"),
            model_calls=solver.get("model_calls"),
            stationarity=solver.get("stationarity"),
            objective=solver.get("objective"),
        )
        row.update({f"prefix_{k}": v for k, v in case["proposal"]["checks"].items()})
        yield {**row, **checks}


def run_study(cfg, out):
    validate(cfg)
    plant = plant_from(cfg)
    refs = {name: reference(cfg, plant, name) for name in ("upper", "lower")}
    write_json(out / "refs.json", refs)
    rows, trace_names, arrivals = [], [], []
    for case in cases(cfg):
        path = out / "traces" / (case["case"] + ".json")
        if path.exists():
            record = read_json(path)
            checksum = record.pop("checksum")
            if (
                checksum != digest(record)
                or record["config_id"] != digest(cfg)
                or record["case"] != case["case"]
            ):
                raise RuntimeError(f"stale trace: {path}")
        else:
            record = measure(cfg, plant, refs[case["demo"]], case)
            record["config_id"] = digest(cfg)
            write_json(path, dict(record, checksum=digest(record)))
        if case["arrival"]:
            arrivals.append(
                dict(
                    case=case["case"],
                    **record["proposal"]["checks"],
                    failures=record["proposal"]["failures"],
                )
            )
        if is_figure(cfg, case):
            figure_case = case["case"]
        trace_names.append(case["case"])
        rows.extend(attempt_rows(record))
    write_csv(out / "attempts.csv", rows)
    write_csv(out / "arrivals.csv", arrivals)
    report = dict(
        settings=cfg,
        figure_case=figure_case,
        cases=trace_names,
        attempts=len(rows),
        demos={
            key: dict(**value["checks"], failures=value["failures"]) for key, value in refs.items()
        },
        affine=affine_check(cfg),
        history_scale=plant.history_scale,
        stage_weights=np.asarray(cfg["stage_diagonal_before_dividing_by_B"]) / cfg["B"],
        methods={},
    )
    for method in METHODS:
        block = [row for row in rows if row["method"] == method]
        report["methods"][method] = dict(
            attempts=len(block),
            safe=sum(int(bool(row["physical_safe"])) for row in block),
            passed=sum(int(row["passed"]) for row in block),
            reasons=dict(Counter(reason for row in block for reason in row["reasons"])),
        )
    write_json(out / "report.json", report)
    failures = [
        f"{name} demonstration  {', '.join(ref['failures'])}"
        for name, ref in refs.items()
        if not ref["valid"]
    ]
    if not report["affine"]["passed"]:
        failures.append("Affine comparison failed. See report.json for both optimizer records.")
    for method, block in report["methods"].items():
        failures.append(
            f"{method}   {block['passed']}/{block['attempts']} passed all gates. "
            f"{block['safe']} physically safe. Nonexclusive failure counts {block['reasons']}"
        )
    write_text(out / "failures.txt", "\n".join(failures) + "\n")
