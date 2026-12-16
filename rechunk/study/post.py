"""Post-training clones and duplicate-supervision reuse."""

from ..io import write_json, read_json, sha256
from .cohorts import design, examples, exposure, validate_bank
from .training import train


def post(cfg, out, key, device, ep, base, banks):
    attempts = [a for file in banks for a in read_json(file / "attempts.json")["rows"]]
    parent = base / "model.pt"
    validate_bank(cfg, attempts)
    table = {"base": dict(model="base", fallback=False, hash=sha256(parent), updates=0)}
    trained = {}
    for name, kind, rows in design(attempts, cfg["conditions"], cfg["equal_count"], key):
        extra = examples(ep, kind, rows)
        code, distinct = exposure(extra)
        folder = out / "models" / code
        if code not in trained:
            if (folder / "training.json").is_file():
                report = read_json(folder / "training.json")
                if (
                    sha256(folder / "model.pt") != report["model"]
                    or report["parent"] != table["base"]["hash"]
                ):
                    raise ValueError("Stale post-training cache")
            else:
                report = train(cfg, folder, key, device, [ep], parent=parent, extra=extra)
            trained[code] = report
        report = trained[code]
        table[name] = dict(
            model=code,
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
