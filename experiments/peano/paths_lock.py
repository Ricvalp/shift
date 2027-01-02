"""Freeze all five exact pushing comparisons before submitting any confirmation fits."""

import argparse
import os
import tempfile
from pathlib import Path

from rechunk.io import digest, encode, read_json

from . import paths_selection as selection
from . import pushing

SEEDS = list(range(4321, 4326))


def protocol():
    return dict(
        version=1,
        dynamics="exact",
        seeds=SEEDS,
        offsets=list(pushing.CONFIRM_OFFSETS),
        offsets_y=list(pushing.CONFIRM_Y),
        primary=["constrained", "shooting"],
        outcomes=list(selection.NAMES),
    )


def freeze(directory):
    """The same H=32 original trajectories inform both pose and safe-passage selection."""
    directory = Path(directory).resolve()
    selected = {}
    sources = {}
    for outcome in selection.NAMES:
        roots = [directory / f"paths-full-{m}-h{h}" for m, h in selection.required(outcome)]
        entry = selection.select(roots, outcome)
        for source in entry["sources"]:
            key = source["maneuver"], source["H"]
            if sources.setdefault(key, source) != source:
                raise ValueError(f"Different source evidence for {key}")
        selected[outcome] = entry
    if len({s["software"] for s in sources.values()}) != 1:
        raise ValueError("The five development plans need identical software")
    content = dict(protocol=protocol(), development=str(directory), selections=selected)
    return dict(content, checksum=digest(content))


def save(path, record):
    """Publish a complete file exclusively, including when two shells try to lock at once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as f:
        f.write(encode(record) + "\n")
        f.flush()
        os.link(f.name, path)


def load(path):
    """Reproduce the exact decision from the completed development roots before submission."""
    record = read_json(path)
    if digest(record) != digest(freeze(record["development"])):
        raise ValueError("Lock no longer matches the development evidence or protocol")
    return record


def describe(record):
    print("Exact pushing confirmation · lock", record["checksum"])
    print("outcome          method          H  B  mm/s    development    BC fallbacks")
    for outcome in selection.NAMES:
        entry = record["selections"][outcome]
        for method, winner in sorted(entry["winners"].items()):
            row = next(
                r
                for r in entry["scores"]
                if r["method"] == method and all(r[k] == v for k, v in winner.items())
            )
            print(
                f"{outcome:16} {method:14} {row['H']:2} {row['B']:2} {row['pulse_mm']:5} "
                f"{row['successes']:6}/{row['trials']:<6} {row['fallbacks']:8}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("runs/peano"))
    parser.add_argument("--out", type=Path, help="New lock file. Omit for read-only preview.")
    args = parser.parse_args()
    record = freeze(args.development)
    describe(record)
    if args.out:
        save(args.out, record)
        print(f"Saved {args.out}")
    else:
        print("Read-only preview. No file written.")


if __name__ == "__main__":
    main()
