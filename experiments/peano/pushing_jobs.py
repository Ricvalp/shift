"""One isolated Experiment 1B worker per seed, teacher shard or policy.

The parent dispatcher owns the lock, immutable receipt and Slurm assignment.
Authoritative training labels come from the proposal journals. The physical
audits are separate observations and never filter the training dataset.
"""

import json
from functools import partial

import numpy as np
import torch

from experiments.pushing_horizons.design import check_groups
from rechunk.artifacts import Journal
from rechunk.io import atomic, digest, read_json, seed, write_csv, write_json
from rechunk.recovery import cli, diagnostics, pushing, students
from rechunk.recovery.transport import dynamics

from . import pushing_bounds as bounds
from .pushing import WINDOWS, _required, _teacher_id, _wm_id, base_id


def _curve(out, logger, prefix, *, wm=False):
    """Recreate completed updates in the new tracking session on a checkpoint retry."""
    log = logger.callback(prefix)
    saved = out / ("resume.pt" if wm else "policy.pt")
    if saved.is_file():
        for row in torch.load(saved, map_location="cpu", weights_only=True)["curve"]:
            log(row["step"], row)
    return log


def inputs(root, config, task, cfg, out, logger):
    """The FM base and both WMs can train concurrently on the same deterministic data."""
    if "maneuver" in config:
        with np.load(root / "reference/data.npz", allow_pickle=False) as archive:
            data = dict(archive)
    else:
        data = pushing.data(cfg, cfg["data_seed"])
    key, kind, device = task["seed"], task["kind"], config["device"]
    if kind == "base":
        cli._save_data(out, data)
        # Match students.pretrain, including its preview, proposal and handoff RNGs.
        net = students.train(
            cfg,
            students._windows(data, cfg["H"]),
            None,
            seed("base", key),
            device,
            out,
            _curve(out, logger, "base"),
        )
        students.preview(cfg, data, net, key, logger)
        if "pulses_mm" in cfg:
            radii = cfg["pulses_mm"]
            sampled = students.proposal_banks(cfg, data, net, key, [r / 1000 for r in radii])
            banks = {r: sampled[r / 1000] for r in radii}
            bounds.check_banks(banks, cfg["K"], pushing.ACTION_LIMIT, pulses=radii)
        else:
            banks = {None: students.proposals(cfg, data, net, key)}
        for radius, bank in banks.items():
            _check_bank(bank, cfg)
            write_json(out / bounds.bank_name(radius), bank)
        _handoffs(cfg, data, net, key, out, "handoffs.json")
        if "development_offsets" in cfg:
            from .pushing_paths import development_grid

            _handoffs(development_grid(cfg), data, net, key, out, "handoffs-development.json")
        return
    wm = pushing.fit(cfg, data, kind, key, device, out, _curve(out, logger, "wm", wm=True))
    lengths = set(config["horizons"])
    if config.get("shooting_horizon"):
        lengths.add(config["shooting_horizon"])
    horizons = {cfg["K"], cfg["H"], *lengths}
    horizons.update(cfg["K"] + b for b in lengths)
    diagnostics.validation(
        "pushing",
        data,
        dynamics(pushing, wm),
        dynamics(pushing),
        sorted(horizons),
        cfg["validation_windows"],
        cfg["data_seed"],
        out,
        logger,
    )


def _handoffs(cfg, data, net, key, out, filename):
    groups = students.handoffs(cfg, data, net, key)
    check_groups(groups, cfg)
    if "gate" in cfg:
        from .pushing_paths import annotate_handoffs

        annotate_handoffs(groups, data, cfg)
    write_json(out / filename, groups)


def _check_bank(bank, cfg):
    """Pair each sampled learner prefix with its assisted version, in original order."""
    expected = [
        (time, draw, condition)
        for time in cfg["train_times"]
        for draw in range(cfg["draws"])
        for condition in ("natural", "assisted")
    ]
    if len(bank) != len(expected):
        raise ValueError("Incomplete pushing proposal bank")
    for i, (row, key) in enumerate(zip(bank, expected, strict=True)):
        if key != (row["time"], row["draw"], row["condition"]) or row["id"] != i:
            raise ValueError(f"Incorrect proposal ordering at {i}")
        u = np.asarray(row["prefix"])
        if (
            u.shape != (cfg["K"], 2)
            or not np.isfinite(u).all()
            or np.max(np.abs(u)) > pushing.ACTION_LIMIT
        ):
            raise ValueError(f"Invalid prefix at {i}")


def _part(bank, shards, index):
    # Interleave whole pairs. A plain stride would segregate natural and
    # assisted proposals whenever the number of shards was even.
    return [s for s in bank if (s["id"] // 2) % shards == index]


def _load_base(root, fit, cfg):
    base = root / base_id(fit)
    with np.load(base / "data.npz", allow_pickle=False) as archive:
        data = dict(archive)
    # Shared clean controls don't use the proposals. Load the reference bank
    # for them so the integrity checks are identical for every student.
    radius = cfg.get("pulse_mm", cfg["pulses_mm"][0]) if "pulses_mm" in cfg else None
    bank = read_json(base / bounds.bank_name(radius))
    _check_bank(bank, cfg)
    return base, data, bank


def _check_label(label, spec, method, geometry, cfg, data):
    if (
        label["method"] != method
        or label["geometry"] != geometry
        or any(label[k] != spec[k] for k in ("id", "condition", "time"))
        or type(label["accepted"]) is not bool
        or ("pulse_mm" in cfg and label.get("proposal_digest") != digest((cfg["pulse_mm"], spec)))
    ):
        raise ValueError(f"Unexpected proposal metadata for {spec['id']}")
    q = spec["time"] + cfg["K"]
    b, h = cfg["B"], cfg["H"]
    if cfg.get("intermediate"):
        if not 0 < cfg["K"] < b <= h or q + h + cfg["K"] > len(data["u"][0]):
            raise ValueError(f"Incomplete second window for {spec['id']}")
        if label["accepted"]:
            state = np.asarray(label["replan_query"])
            if (
                state.shape != (8,)
                or not np.isfinite(state).all()
                or not 0 <= label["extended_suffix_error"] <= cfg["suffix_tol"]
            ):
                raise ValueError(f"Invalid next replan for {spec['id']}")
    if not label["accepted"]:
        return
    actions = np.asarray(label["actions"])
    query = np.asarray(label["query"])
    if (
        actions.shape != (h, 2)
        or not np.isfinite(actions).all()
        or query.shape != (8,)
        or not np.isfinite(query).all()
        or np.max(np.abs(actions)) > pushing.ACTION_LIMIT
        or not np.array_equal(actions[b:], data["u"][0, q + b : q + h])
        or not 0 <= label["endpoint_error"] <= cfg["solver"]["endpoint_tol"]
    ):
        raise ValueError(f"Invalid accepted label for {spec['id']}")


def teacher(root, config, task, cfg, out, logger):
    key, method, kind = task["seed"], task["method"], task["kind"]
    _, data, bank = _load_base(root, key, cfg)
    model = dynamics(pushing)
    if kind != "exact":
        from rechunk.recovery.pushing_learning import _identity

        wm_dir = root / _wm_id(key, kind)
        # WMs train alongside the base. Verify the actual training and validation
        # arrays against the WM receipt before performing any learned corrections.
        if read_json(wm_dir / "validation.json")["identity"] != _identity(cfg, data, key, kind):
            raise ValueError(f"{kind} checkpoint and FM base disagree on the data or fit seed")
        model = dynamics(pushing, pushing.load(cfg, kind, wm_dir))

    shard = _part(bank, config["shards"], task["shard"])
    journal = Journal(out / "candidates.jsonl")
    audits, restarts = [], []

    def generate(spec):
        label = students.make_label(cfg, data, model, spec, method, key=key)
        if "pulse_mm" in cfg:
            label["proposal_digest"] = digest((cfg["pulse_mm"], spec))
        return label

    for spec in shard:
        label = journal.get(
            f"{method}-{spec['id']}",
            partial(generate, spec),
        )
        _check_label(label, spec, method, task["geometry"], cfg, data)
        audits.append(students.physical(cfg, data, model, spec, label))
        diag = label.get("diagnostics", {})
        if "pulse_mm" in task:
            audits[-1].update(pulse_mm=task["pulse_mm"], proposal_digest=label["proposal_digest"])
        if method == "constrained":
            audits[-1]["bounded_attempted"] = diag.get("bounded_attempted", False)
            for field in (
                "active_bounds",
                "bounded_failure",
                "smooth_reason",
                "entries",
                "releases",
                "min_slack",
                "accepted_steps",
                "rejected_steps",
                "repairs",
            ):
                audits[-1][field] = diag.get(field)
        for attempt in diag.get("restart_log", []):
            restarts.append(
                dict(
                    id=spec["id"],
                    condition=spec["condition"],
                    time=spec["time"],
                    key=diag["key"],
                    selected=attempt["restart"] == diag["selected_restart"],
                    label_accepted=label["accepted"],
                    **attempt,
                )
            )
    if len(journal.rows) != len(shard):
        raise ValueError("Unexpected rows in teacher journal")
    write_csv(out / "physical.csv", audits)
    diagnostics.rejection_counts(audits, out, logger)
    if method == "shooting":
        write_csv(out / "restarts.csv", restarts)
    logger.metrics(
        "correction",
        {
            "attempted": len(audits),
            "accepted": sum(r["accepted"] for r in audits),
            "seconds": sum(r["solver_seconds"] for r in audits),
        },
    )
    if task["shard"] == 0:
        # Fixed source and draw across methods, including failures.
        t = cfg["phases"]["contact"] if "maneuver" in cfg else 17
        spec = min(shard, key=lambda s: (abs(s["time"] - t), s["id"]))
        label = journal.rows[f"{method}-{spec['id']}"]
        students._show_correction(cfg, data, model, spec, label, logger)


def _check_decision(label, row, source, horizon=None):
    """Match physical audit metadata to the immutable journal and returned commands."""
    if any(row[k] != label[k] for k in ("accepted", "reason", "proposal_digest")):
        raise ValueError(f"Audit differs from teacher decision in {source}")
    if label["method"] != "constrained":
        return
    diag = label.get("diagnostics", {})
    active = diag.get("active_bounds")
    attempted = str(diag.get("bounded_attempted", False))
    saved = "" if active is None else str(active)
    if row["bounded_attempted"] != attempted or row["active_bounds"] != saved:
        raise ValueError(f"Bound diagnostics differ in {source}")
    if label["accepted"]:
        # A saturated command in the fixed suffix isn't a solver variable.
        v = np.asarray(label["actions"])[:horizon] / pushing.ACTION_LIMIT
        if active != np.count_nonzero(1 - np.abs(v) <= diag["active_tol"]):
            raise ValueError(f"Incorrect active velocity count in {source}")


def _labels(root, config, task, cfg, data, bank, method, *, audit=None):
    """Read immutable shards in read-only mode. Require one decision for every proposal."""
    geometry = task["geometry"] if method in ("direct", "lift") else "standard"
    accepted = {}
    for i in range(config["shards"]):
        source = _teacher_id(
            task["seed"], task["kind"], task["B"], geometry, method, i, task.get("pulse_mm")
        )
        with (root / source / "candidates.jsonl").open() as f:
            for spec, line in zip(_part(bank, config["shards"], i), f, strict=True):
                record = json.loads(line)
                label = record["value"]
                if (
                    record["id"] != f"{method}-{spec['id']}"
                    or digest(label) != record["hash"]
                    or not line.endswith("\n")
                ):
                    raise ValueError(f"Corrupt proposal in {source}")
                _check_label(label, spec, method, geometry, cfg, data)
                if audit is not None:
                    _check_decision(label, audit[spec["id"]], source, cfg["B"])
                if label["accepted"]:
                    accepted[spec["id"]] = label
    return accepted


def _two_windows(cfg, data, rows, mode):
    """Block 1 starts at q. Block 2 repeats q or starts at q+K for the same IDs."""
    k, b, h = cfg["K"], cfg["B"], cfg["H"]
    if mode not in WINDOWS or not 0 < k < b <= h:
        raise ValueError("Invalid intermediate supervision protocol")
    x = np.stack([r["query"] for r in rows])
    u = np.stack([r["actions"] for r in rows])
    if mode == "repeat":
        return np.concatenate((x, x)), np.concatenate((u, u))
    # The first window already includes the expert suffix up to q+H. Keep
    # its last H-K entries, then append exactly K more demonstration actions.
    commands = data["u"][0]
    ends = [r["time"] + k + h for r in rows]
    if any(end + k > len(commands) for end in ends):
        raise ValueError("Expert suffix truncated at the next replan")
    tail = np.stack([commands[end : end + k] for end in ends])
    shifted = np.concatenate((u[:, k:], tail), axis=1)
    next_x = np.stack([r["replan_query"] for r in rows])
    return np.concatenate((x, next_x)), np.concatenate((u, shifted))


def clean_targets(policy, labels, cfg, expert, commands):
    """Keep accepted proposal IDs and multiplicity. Replace only the named training fields."""
    if policy not in bounds.COPIES.values():
        return labels
    result = {}
    for i, row in labels.items():
        q = row["time"] + cfg["K"]
        end = q + cfg["H"]
        if q < 0 or end > len(commands):
            raise ValueError(f"Incomplete demonstration window at {q}")
        query = expert[q] if policy == bounds.COPIES["duplicate"] else row["query"]
        result[i] = dict(row, query=query, actions=commands[q:end])
    return result


def _cohort(root, config, task, cfg, data, bank):
    """Construct the native cohort from just the journals used by this policy."""
    name = task["policy"]
    methods = _required(task["method"], name)
    if not methods:
        return None, []
    if "pulse_mm" in task:
        labels = {m: _labels(root, config, task, cfg, data, bank, m) for m in methods}
        ids = bounds.select_ids(task, labels)
        if not ids:
            return None, []
        rows = [labels[task["method"]][i] for i in ids]
        for i, row in zip(ids, rows, strict=True):
            if any(
                i in group and not np.allclose(group[i]["query"], row["query"], rtol=0, atol=1e-12)
                for group in labels.values()
            ):
                raise ValueError(f"Different teacher queries for proposal {i}")
        if name in bounds.COPIES.values():
            targets = clean_targets(name, labels[task["method"]], cfg, data["x"][0], data["u"][0])
            rows = [targets[i] for i in ids]
        pairs = np.stack([r["query"] for r in rows]), np.stack([r["actions"] for r in rows])
        return pairs, ids
    labels = {"lift": {}, "direct": {}, "fixed": {}}
    for method in methods:
        labels[method] = _labels(root, config, task, cfg, data, bank, method)
    for policy, pairs, ids in students.cohorts(cfg, data, labels):
        if policy == name:
            if ids and "supervision" in task:
                rows = [labels[task["method"]][i] for i in ids]
                pairs = _two_windows(cfg, data, rows, task["supervision"])
            return pairs, ids
    raise ValueError(f"Unknown policy {name}")


def student(root, config, task, cfg, out, logger):
    """Fit from the common base, then close the loop without calls to the teacher."""
    key, name, device = task["seed"], task["policy"], config["device"]
    inputs = root / "prepare" if "refit_from" in config else root
    base, data, bank = _load_base(inputs, key, cfg)
    groups = read_json(base / "handoffs.json")
    check_groups(groups, cfg)
    parent, net = students.load(cfg, base / "policy.pt", device)
    if parent["step"] != cfg["base_steps"]:
        raise ValueError("Incomplete base checkpoint")

    if "refit_from" in config:
        from . import pushing_refit

        pairs, ids = pushing_refit.cohort(inputs, task, bank)
    else:
        pairs, ids = _cohort(root, config, task, cfg, data, bank)
    fallback = name not in ("Base", "Continued BC") and pairs is None
    mode = task.get("supervision")
    cohort = {"policy": name, "ids": ids, "fallback": fallback}
    if "pulse_mm" in task:
        cohort["pulse_mm"] = task["pulse_mm"]
        if pairs is not None:
            with atomic(out / "windows.npz") as tmp:
                np.savez_compressed(tmp, ids=ids, x=pairs[0], u=pairs[1])
    if mode:
        cohort.update(supervision=mode, windows=2 * len(ids))
        if pairs is not None:
            # Save the unscaled training rows in sampler order. Each proposal
            # appears once per block. The policy sees only state and commands.
            times = np.array([bank[i]["time"] + cfg["K"] for i in ids])
            shift = cfg["K"] if mode == "intermediate" else 0
            with atomic(out / "windows.npz") as tmp:
                np.savez_compressed(
                    tmp,
                    ids=np.tile(ids, 2),
                    q=np.concatenate((times, times + shift)),
                    x=pairs[0],
                    u=pairs[1],
                )
    write_json(out / "cohort.json", cohort)
    if name != "Base":
        net = students.train(
            cfg,
            students._windows(data, cfg["H"]),
            pairs,
            seed("post", key),
            device,
            out,
            _curve(out, logger, "post"),
            parent,
            two_windows=bool(mode and pairs is not None),
        )
    if "refit_from" in config:
        pushing_refit.check_training(inputs, task, cfg, out)
    examples = _evaluate(cfg, data, net, task, groups, out, ids, fallback, logger, "policy")
    if "development_offsets" in cfg:
        from .pushing_paths import development_grid

        previous = development_grid(cfg)
        secondary = read_json(base / "handoffs-development.json")
        check_groups(secondary, previous)
        _evaluate(
            previous,
            data,
            net,
            task,
            secondary,
            out / "development",
            ids,
            fallback,
            logger,
            "development",
        )
    # Identical prescribed handoff and draw, chosen before seeing any outcomes.
    q, x = examples["contact"]
    title = {"ReCHUNK": "PATCH", "Shooting": "CCIL-MS"}.get(name, name)
    if "pulse_mm" in task:
        title += f" · {task['pulse_mm']} mm/s"
    if mode:
        title += " · " + mode
    if fallback:
        title += " (BC)"
    logger.movie(
        "contact",
        {"Expert": data["x"][0, q:], title: x},
        goal=data["goal"],
        dt=pushing.DT,
        **({"gate": cfg["gate"]} if "gate" in cfg else {}),
    )


def _evaluate(cfg, data, net, task, groups, out, ids, fallback, logger, metric):
    key, name, mode = task["seed"], task["policy"], task.get("supervision")
    rows, examples = students.evaluate(cfg, data, net, key, name, groups, out)
    fields = ("success", "final_success", "min_goal_error")
    if "gate" in cfg:
        from .pushing_paths import passage_rows

        for row, extra in zip(rows, passage_rows(out, groups, cfg["gate"]), strict=True):
            row.update(extra)
        fields += ("safe_final_success", "collision", "clearance_m", "crossed")
    for row in rows:
        row.update(distinct_labels=len(ids), fallback=fallback)
        if "pulse_mm" in task:
            row["pulse_mm"] = task["pulse_mm"]
        if mode:
            row["supervision"] = mode
    write_csv(out / "evaluation.csv", rows)
    metrics = {"policy": name, "distinct_labels": len(ids), "fallback": fallback}
    if "pulse_mm" in task:
        metrics["pulse_mm"] = task["pulse_mm"]
    if mode:
        metrics.update(
            supervision=mode,
            training_windows=2 * len(ids),
            replan_examples_per_update=(
                cfg["policy_batch"] // 4 if ids and mode == "intermediate" else 0
            ),
        )
    for split in ("controlled", "natural", "nominal"):
        selected = [r for r in rows if r["type"] == split]
        metrics[f"{split}_trials"] = len(selected)
        for field in fields:
            metrics[f"{split}_{field}"] = float(np.mean([r[field] for r in selected]))
    metrics["zero_success"] = float(
        np.mean([r["success"] for r in rows if r.get("dx") == r.get("dy") == 0])
    )
    logger.metrics(metric, metrics)
    write_csv(out / "policy.csv", [metrics])
    return examples
