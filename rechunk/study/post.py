"""Post-training clones and duplicate-supervision reuse."""

from ..io import read_json, sha256, write_json
from .cohorts import design, examples, exposure, validate_bank
from .training import train
from .training_tracking import log_arms, replay_model, series


def post(cfg, out, key, device, demo, base, banks, *, tracker=None):
    attempts = [a for file in banks for a in read_json(file / "attempts.json")["rows"]]
    parent = base / "model.pt"
    validate_bank(cfg, attempts)
    table = {"base": dict(model="base", fallback=False, hash=sha256(parent), updates=0)}
    trained = {}
    models = {}
    for name, kind, rows in design(attempts, cfg["conditions"], cfg["equal_count"], key):
        extra = examples(demo.reference, kind, rows)
        code, distinct = exposure(extra)
        folder = out / "models" / code
        if code not in trained:
            prefix = models[code] = series("post", name)
            if (folder / "training.json").is_file():
                report = read_json(folder / "training.json")
                if (
                    sha256(folder / "model.pt") != report["model"]
                    or report["parent"] != table["base"]["hash"]
                ):
                    raise ValueError("Stale post-training cache")
                if tracker is not None:
                    tracker.send(replay_model, prefix, report)
            else:
                report = train(
                    cfg,
                    folder,
                    key,
                    device,
                    [demo],
                    parent=parent,
                    extra=extra,
                    tracker=tracker,
                    arm=name,
                )
            trained[code] = report
        report = trained[code]
        table[name] = dict(
            model=code,
            curve=models[code],
            kind=kind,
            hash=report["model"],
            updates=report["updates"],
            fallback=kind != "bc" and not rows,
            distinct=distinct,
            labels=len(rows),
            distinct_sources=len({r["t"] for r in rows}),
            added_seen=report["added_seen"],
            total=report["total"],
            added_total=report["added_total"],
            ids=[a["id"] for a in rows],
            sources=[a["t"] + 4 for a in rows],
            exposure=report["added_counts"],
        )
        write_json(out / "progress.json", dict(completed=list(table), unique_post=len(trained)))
    write_json(out / "arms.json", table)
    if tracker is not None:
        tracker.send(log_arms, table, models)
