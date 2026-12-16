"""Replay certification, selection and simulator-native alternative.

Only explicit user commands run this module's scientific procedures.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from rechunk.io import digest, read_json, sha256, write_csv, write_json

from .manifest import PHASES, audited, commit, dataset, load_selection, provenance, version_info
from .records import save_arrays, wrap
from .sim import SUCCESS, Sim, coverage, geometric_contact, protocol


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def phase_windows(obs, contacts, overlap, cfg):
    """Classify prefix start t by events ending at or before q. Keep overlaps."""
    k = cfg["K"]
    n = len(obs) - 1
    phase = cfg["phase"]
    onset = first(contacts)
    valid = {name: [] for name in PHASES}
    evaluation = {name: [] for name in PHASES}
    for t in range(1, n - 2 * k + 1):
        q = t + k
        if np.max(overlap[: q + 1]) >= SUCCESS:
            continue
        j = q - phase["push_contacts"]
        events = {
            "approach": onset is not None and q < onset,
            "contact": onset is not None and t < onset <= q,
            "push": (
                np.all(contacts[j + 1 : q + 1])
                and np.linalg.norm(obs[q, 2:4] - obs[j, 2:4]) >= phase["push_min_px"]
            ),
            "rotation": abs(obs[q, 4] - obs[t, 4]) >= phase["rotation_rad"],
            "alignment": overlap[q] >= phase["alignment_coverage"],
        }
        for name, occurred in events.items():
            if occurred:
                evaluation[name].append(t)
                if q + cfg["H"] <= n:
                    valid[name].append(t)
    # Choose the earlier median, without substituting a phase that never occurred.
    anchors = {name: times[(len(times) - 1) // 2] for name, times in evaluation.items() if times}
    return (
        {name: times for name, times in valid.items() if times},
        anchors,
        {name: len(times) for name, times in evaluation.items()},
    )


def _initial_error(actual, recorded):
    return {
        "pusher_px": float(np.linalg.norm(actual[:2] - recorded[:2])),
        "object_px": float(np.linalg.norm(actual[2:4] - recorded[2:4])),
        "angle_rad": float(abs(wrap(actual[4] - recorded[4]))),
    }


def identify_reset(i, recorded, cfg):
    """Resolve the legacy switch using only the initial pose, never replay score."""
    tolerance = cfg["tolerance"]
    seed = cfg["reset_seed_offset"] + i
    candidates = {}
    diagnostics = []
    matches = []
    for legacy in (False, True):
        reset = dict(seed=seed, legacy=legacy, branch_absolute=tolerance["branch_absolute"])
        candidate = candidates[legacy] = Sim(reset)
        err = _initial_error(candidate.obs, recorded)
        matched = (
            max(err["pusher_px"], err["object_px"]) <= tolerance["reset_position_px"]
            and err["angle_rad"] <= tolerance["reset_angle_rad"]
        )
        diagnostics.append(dict(legacy=legacy, matched=matched, **err))
        if matched:
            matches.append(legacy)
    # An unverified attempt is retained for diagnosis. Its trajectory can
    # only be selected under the explicitly different native condition.
    certified = len(matches) == 1
    legacy = matches[0] if certified else cfg["native_legacy_without_match"]
    return candidates[legacy], certified, diagnostics


def check_timing(obs, actions):
    """Independent 10 Hz pusher recursion from rest, before observing replay."""
    p = obs[0, :2].copy()
    v = np.zeros(2)
    positions = [p.copy()]
    for target in actions[:-1]:
        for _ in range(10):
            v += 0.01 * (100 * (target - p) - 20 * v)
            p += 0.01 * v
        positions.append(p.copy())
    positions = np.asarray(positions)
    actual = obs[:, :2]
    error = np.linalg.norm(positions - actual, axis=1)
    return error, {
        "aligned_mean_px": float(np.mean(error[1:])),
        "minus_one_mean_px": float(np.linalg.norm(positions[1:] - actual[:-1], axis=1).mean()),
        "plus_one_mean_px": float(np.linalg.norm(positions[:-1] - actual[1:], axis=1).mean()),
    }


def replay(sim, actions):
    rows = [sim.state()]
    for action in actions:
        if sim.done:
            break
        sim.step(action)
        rows.append(sim.state())

    def series(key):
        return np.asarray([s[key] for s in rows])

    return {
        "applied": actions[: sim.t],
        "replay_obs": series("obs"),
        "replay_time_s": series("t") / 10.0,
        "replay_history": series("history"),
        "replay_coverage": series("coverage"),
        "replay_reward": series("reward"),
        "replay_terminated": series("done"),
        "pusher_contact": series("contact"),
        "n_contacts": series("n_contacts"),
        "pusher_velocity": series("pusher_velocity"),
        "block_velocity": series("block_velocity"),
        "block_angular_velocity": series("block_angular_velocity"),
    }


def probe(reset, trace, cfg):
    """Rebuild a checkpoint at first pusher contact and compare through a probe."""
    n = len(trace["applied"])
    contact_t = first(trace["pusher_contact"])
    t = n // 2 if contact_t is None else min(contact_t, max(0, n - 1))
    # Use the same replay checkpoint API as downstream branches. Compare
    # the reconstructed world with the uninterrupted run including its history.
    restored = Sim.restore({"reset": reset, "actions": trace["applied"][:t]})
    errors = []
    matches = []
    end = min(n, t + cfg["branch_probe_steps"])
    for j in range(t, end + 1):
        if j != t:
            if restored.done:
                break
            restored.step(trace["applied"][j - 1])
        state = restored.state()
        errors.append(
            max(
                np.max(np.abs(np.asarray(state[key]) - trace[column][j]))
                for key, column in (
                    ("history", "replay_history"),
                    ("coverage", "replay_coverage"),
                    ("reward", "replay_reward"),
                    ("pusher_velocity", "pusher_velocity"),
                    ("block_velocity", "block_velocity"),
                    ("block_angular_velocity", "block_angular_velocity"),
                )
            )
        )
        matches.append(
            bool(
                restored.done == trace["replay_terminated"][j]
                and restored.contact == trace["pusher_contact"][j]
                and restored.n_contacts == trace["n_contacts"][j]
            )
        )
    complete = len(errors) == end - t + 1 and end > t
    return {
        "t": t,
        "steps": len(errors) - 1,
        "max_absolute": float(max(errors)),
        "events_match": all(matches),
        "complete": complete,
        "passed": bool(
            complete and all(matches) and max(errors) <= cfg["tolerance"]["branch_absolute"]
        ),
    }


def compare(obs, counts, trace):
    """Align the available overlap only, keeping the real replay terminal separate."""
    m = min(len(obs), len(trace["replay_obs"]))
    rec = obs[:m]
    replayed = trace["replay_obs"][:m]
    recorded_coverage = np.asarray([coverage(o) for o in obs])
    pusher_delta = replayed[:, :2] - rec[:, :2]
    block_delta = replayed[:, 2:4] - rec[:, 2:4]
    step_delta = np.linalg.norm(np.diff(replayed[:, :4], axis=0), axis=1) - np.linalg.norm(
        np.diff(rec[:, :4], axis=0), axis=1
    )
    trace.update(
        recorded_coverage=recorded_coverage,
        recorded_step_px=np.linalg.norm(np.diff(obs[:, :4], axis=0), axis=1),
        replay_step_px=np.linalg.norm(np.diff(trace["replay_obs"][:, :4], axis=0), axis=1),
        pusher_px=np.linalg.norm(pusher_delta, axis=1),
        object_px=np.linalg.norm(block_delta, axis=1),
        angle_rad=np.abs(wrap(replayed[:, 4] - rec[:, 4])),
        coverage=np.abs(trace["replay_coverage"][:m] - recorded_coverage[:m]),
        step_px=np.abs(step_delta),
    )
    maxima = {
        key: float(np.max(trace[key], initial=0))
        for key in ("pusher_px", "object_px", "angle_rad", "coverage", "step_px")
    }
    if np.all(counts < 0):
        # If contacts were never logged, compare like with like and retain
        # exact collision events separately. Geometry is a node-level proxy.
        rec_mask = geometric_contact(rec)
        sim_mask = geometric_contact(replayed)
    else:
        rec_mask = counts[:m] > 0
        sim_mask = trace["n_contacts"][:m] > 0
    # Reset contact counters may be cleared by step(None) during teleop wait.
    a, b = first(rec_mask[1:]), first(sim_mask[1:])
    contacts = {
        "first_recorded": None if a is None else a + 1,
        "first_replay": None if b is None else b + 1,
        "first_pusher": first(trace["pusher_contact"]),
        "status_disagreements": int(np.count_nonzero(rec_mask[1:] != sim_mask[1:])),
    }
    return maxima, contacts, m


def audit_episode(i, data, cfg, condition, is_train):
    obs = data["obs"]
    actions = data["actions"]
    tolerance = cfg["tolerance"]
    model_timing, lag = check_timing(obs, actions)
    sim, certified, init = identify_reset(i, obs[0], cfg)
    trace = replay(sim, actions)
    trace["timing_px"] = model_timing
    errors, contacts, m = compare(obs, data["n_contacts"], trace)
    branch = probe(sim.reset, trace, cfg)
    public = condition == "public"
    n = m - 1 if public else sim.t
    # Never label from or evaluate beyond the first success, including
    # the boundary case where the native termination comparison is strict.
    for overlaps in (
        [trace["replay_coverage"], trace["recorded_coverage"]]
        if public
        else [trace["replay_coverage"]]
    ):
        hit = first(overlaps >= SUCCESS)
        if hit is not None:
            n = min(n, hit)
    windows, anchors, evaluation_counts = phase_windows(
        trace["replay_obs"][: n + 1],
        trace["pusher_contact"][: n + 1],
        trace["replay_coverage"][: n + 1],
        cfg,
    )
    reasons = []
    if not is_train:
        reasons.append("validation")
    if np.max(model_timing) > tolerance["timing_px"]:
        reasons.append("record_timing")
    if public:
        if not certified:
            reasons.append("unverified_seed_or_reset_order")
        reasons.extend(k for k in errors if errors[k] > tolerance[k])
        if np.max(np.abs(trace["replay_obs"][:m, 4] - obs[:m, 4])) > tolerance["angle_rad"]:
            reasons.append("online_angle_branch")
        a, b = contacts["first_recorded"], contacts["first_replay"]
        if (a is None) != (b is None) or (
            a is not None and abs(a - b) > tolerance["first_contact_steps"]
        ):
            reasons.append("first_contact")
    if not sim.done:
        reasons.append("no_native_success")
    if not branch["passed"]:
        reasons.append("branch_probe")
    n_valid = len(set(t for group in windows.values() for t in group))
    if n_valid < cfg["min_windows"]:
        reasons.append("too_few_label_windows")
    if not anchors:
        reasons.append("no_handoff_phase")
    report = {
        "id": i,
        "condition": condition,
        "N_policy": 1,
        "N_WM": cfg["train_count"],
        "split": "train" if is_train else "val",
        "eligible": not reasons,
        "reasons": reasons,
        "transitions": n,
        "recorded_actions": len(actions),
        "applied_actions": sim.t,
        "aligned_observations": m,
        "successful": sim.done,
        "success_step": sim.t if sim.done else None,
        "recorded_success_step": first(trace["recorded_coverage"] >= SUCCESS),
        "replay_peak_coverage": float(np.max(trace["replay_coverage"])),
        "recorded_peak_coverage": float(np.max(trace["recorded_coverage"])),
        "initial_pose_before_settle": sim.initial,
        "reset": sim.reset,
        "reset_verified_against_public": certified,
        "reset_checks": init,
        "timing_max_px": float(np.max(model_timing)),
        "timing": lag,
        "errors": errors,
        "contacts": contacts,
        "branch_probe": branch,
        "phases": windows,
        "anchors": anchors,
        "n_valid": n_valid,
        "proposal_counts": {k: len(windows.get(k, [])) for k in PHASES},
        "evaluation_counts": evaluation_counts,
    }
    return report, trace


def audit(args):
    started = time.time()
    ds = dataset(args.root)
    setup = ds["identity"]
    cfg = setup["cfg"]
    destination = args.root / "audit" / args.condition
    if (destination / "COMPLETE.json").exists():
        return audited(args.root, ds, args.condition)
    base = dict(
        dataset=ds["fingerprint"],
        condition=args.condition,
        simulator=protocol(),
        version=version_info(("numpy", "pymunk", "shapely")),
        N_policy=1,
        N_WM=len(setup["train"]),
    )
    request = digest(base)
    files = {}
    rows = []
    for i in range(cfg["episodes"]):
        source = args.root / "dataset" / f"episodes/{i}.npz"
        trace_path = destination / f"traces/{i}.npz"
        report_path = destination / f"traces/{i}.json"
        if report_path.exists():
            row = read_json(report_path)
            if (
                row["id"] != i
                or row["request"] != request
                or row["trace_sha256"] != sha256(trace_path)
            ):
                raise ValueError(
                    f"Stale partial replay {i}. Isolate the previous audit before retrying."
                )
        else:
            with np.load(source, allow_pickle=False) as data:
                row, trace = audit_episode(i, data, cfg, args.condition, i in setup["train"])
            save_arrays(trace_path, **trace)
            row.update(request=request, trace_sha256=sha256(trace_path))
            write_json(report_path, row)
        rows.append(row)
        files[f"traces/{i}.npz"] = row["trace_sha256"]
        files[f"traces/{i}.json"] = sha256(report_path)
        if (i + 1) % 10 == 0:
            print(f"Replay audit {i + 1}/{cfg['episodes']}", flush=True)

    # Determine order before filtering, with a stream independent of the split.
    order = np.random.default_rng(cfg["selection_seed"]).permutation(setup["train"]).tolist()
    eligible = [i for i in order if rows[i]["eligible"]]
    timing = [r["id"] for r in rows if "record_timing" in r["reasons"]]
    cols = (
        "id",
        "condition",
        "split",
        "N_policy",
        "N_WM",
        "eligible",
        "reasons",
        "recorded_actions",
        "applied_actions",
        "transitions",
        "aligned_observations",
        "successful",
        "success_step",
        "recorded_success_step",
        "recorded_peak_coverage",
        "replay_peak_coverage",
        "reset_verified_against_public",
        "timing_max_px",
        "n_valid",
        "proposal_counts",
        "evaluation_counts",
        "anchors",
    )
    write_csv(
        destination / "eligibility.csv",
        [
            {
                **{k: row[k] for k in cols},
                **row["reset"],
                **row["errors"],
                **row["contacts"],
                **row["timing"],
                "branch_passed": row["branch_probe"]["passed"],
                "branch_max_absolute": row["branch_probe"]["max_absolute"],
            }
            for row in rows
        ],
    )
    summary = {
        "condition": args.condition,
        "N_policy": 1,
        "N_WM": len(order),
        "eligible": len(eligible),
        "eligible_order": eligible,
        "training_order": order,
        "selection_seed": cfg["selection_seed"],
        "nominal_success_train": sum(int(rows[i]["successful"]) for i in order),
        "reset_verified_train": sum(int(rows[i]["reset_verified_against_public"]) for i in order),
        "excluded_train_counts": dict(Counter(r for i in order for r in rows[i]["reasons"])),
        "timing_failures_all": timing,
        "contact_source": setup["contact_source"],
        "warning": (
            "Action timing inconsistent. Verify export, PD and timestamps."
            if timing
            else "Insufficient eligible references for the five-reference design."
            if len(eligible) < 5
            else None
        ),
    }
    write_json(destination / "summary.json", summary)
    for name in ("summary.json", "eligibility.csv"):
        files[name] = sha256(destination / name)
    return commit(destination, {**base, "files": files}, {**summary, "run": provenance(started)})


def select(args):
    started = time.time()
    ds = dataset(args.root)
    info = audited(args.root, ds, args.condition)
    if info["timing_failures_all"]:
        raise ValueError("WM timing mismatch in dataset. Inspect summary.json and eligibility.csv.")
    excluded = sorted(set(args.exclude_development))
    if not set(excluded) <= set(ds["identity"]["train"]):
        raise ValueError("Development exclusions must be training IDs")
    chosen = [i for i in info["eligible_order"] if i not in excluded][: args.count]
    if len(chosen) != args.count:
        raise ValueError(
            f"Need {args.count} eligible references but only {len(chosen)} available. "
            "Read eligibility.csv and docs/data.md before changing conditions."
        )
    directory = args.root / "audit" / args.condition
    anchors = {str(i): read_json(directory / f"traces/{i}.json")["anchors"] for i in chosen}
    identity = dict(
        refs=chosen,
        anchors=anchors,
        excluded=excluded,
        condition=args.condition,
        audit=info["fingerprint"],
        dataset=ds["fingerprint"],
        version=version_info(),
        N_policy=1,
        N_WM=len(ds["identity"]["train"]),
    )
    if (args.root / "SELECTED.json").exists():
        if digest(identity) != load_selection(args.root)["fingerprint"]:
            raise ValueError("Selection is immutable. Use a fresh root for a different cohort.")
    else:
        commit(args.root, identity, {"run": provenance(started)}, "selection.json", "SELECTED.json")
    return load_selection(args.root)
