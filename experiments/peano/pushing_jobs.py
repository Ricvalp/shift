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
        bank = students.proposals(cfg, data, net, key)
        _check_bank(bank, cfg)
        groups = students.handoffs(cfg, data, net, key)
        check_groups(groups, cfg)
        write_json(out / "proposals.json", bank)
        write_json(out / "handoffs.json", groups)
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
    bank = read_json(base / "proposals.json")
    _check_bank(bank, cfg)
    return base, data, bank


def _check_label(label, spec, method, geometry, cfg, data):
    if (
        label["method"] != method
        or label["geometry"] != geometry
        or any(label[k] != spec[k] for k in ("id", "condition", "time"))
        or type(label["accepted"]) is not bool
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
    for spec in shard:
        label = journal.get(
            f"{method}-{spec['id']}",
            partial(students.make_label, cfg, data, model, spec, method, key=key),
        )
        _check_label(label, spec, method, task["geometry"], cfg, data)
        audits.append(students.physical(cfg, data, model, spec, label))
        diag = label.get("diagnostics", {})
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
        spec = min(shard, key=lambda s: (abs(s["time"] - 17), s["id"]))
        label = journal.rows[f"{method}-{spec['id']}"]
        students._show_correction(cfg, data, model, spec, label, logger)


def _labels(root, config, task, cfg, data, bank, method):
    """Read immutable shards in read-only mode. Require one decision for every proposal."""
    geometry = task["geometry"] if method in ("direct", "lift") else "standard"
    accepted = {}
    for i in range(config["shards"]):
        source = _teacher_id(task["seed"], task["kind"], task["B"], geometry, method, i)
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


def _cohort(root, config, task, cfg, data, bank):
    """Construct the native cohort from just the journals used by this policy."""
    name = task["policy"]
    methods = _required(task["method"], name)
    if not methods:
        return None, []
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
    base, data, bank = _load_base(root, key, cfg)
    groups = read_json(base / "handoffs.json")
    check_groups(groups, cfg)
    parent, net = students.load(cfg, base / "policy.pt", device)
    if parent["step"] != cfg["base_steps"]:
        raise ValueError("Incomplete base checkpoint")

    pairs, ids = _cohort(root, config, task, cfg, data, bank)
    fallback = name not in ("Base", "Continued BC") and pairs is None
    mode = task.get("supervision")
    cohort = {"policy": name, "ids": ids, "fallback": fallback}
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
    rows, examples = students.evaluate(cfg, data, net, key, name, groups, out)
    for row in rows:
        row.update(distinct_labels=len(ids), fallback=fallback)
        if mode:
            row["supervision"] = mode
    write_csv(out / "evaluation.csv", rows)
    metrics = {"policy": name, "distinct_labels": len(ids), "fallback": fallback}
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
        for field in ("success", "final_success", "min_goal_error"):
            metrics[f"{split}_{field}"] = float(np.mean([r[field] for r in selected]))
    metrics["zero_success"] = float(
        np.mean([r["success"] for r in rows if r.get("dx") == r.get("dy") == 0])
    )
    logger.metrics("policy", metrics)
    write_csv(out / "policy.csv", [metrics])
    # Identical prescribed handoff and draw, chosen before seeing any outcomes.
    q, x = examples["contact"]
    title = {"ReCHUNK": "PATCH", "Shooting": "CCIL-MS"}.get(name, name)
    if mode:
        title += " · " + mode
    if fallback:
        title += " (BC)"
    logger.movie(
        "contact",
        {"Expert": data["x"][0, q:], title: x},
        goal=data["goal"],
        dt=pushing.DT,
    )
