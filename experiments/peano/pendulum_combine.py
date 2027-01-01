"""Print the paired confirmation across five fresh completed Peano pendulum banks."""

import argparse
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from rechunk.io import digest, read_json

from . import pendulum, state
from .pendulum_report import _check_cases, scopes

N = 5


def _rates(rows, cfg):
    """Recover exact integer counts so roundoff cannot turn tied banks into wins."""
    counts = {}
    groups = scopes([])
    expected = {
        (h, "equal" if pool.startswith("equal-") else pool, arm, scope)
        for h in (1, pendulum.B)
        for pool, arms in pendulum.pools(cfg)
        for arm in arms
        for scope in groups
    }
    per_episode = {"anchor": 2, "perturbed": 8, "late": 7, "duration-t100": 4, "duration-t350": 4}
    for row in rows:
        key = row["H"], row["pool"], row["arm"], row["scope"]
        values = row["by_fit"]
        n = cfg["episodes"] * per_episode.get(row["scope"], 1)
        if row["pool"] == "equal":
            n *= cfg["equal_repeats"]
        if (
            key not in expected
            or key in counts
            or row["fits"] != N
            or len(values) != N
            or type(row["fallback"]) is not bool
            or not all(0 <= v <= 1 and abs(v * n - round(v * n)) < 1e-8 for v in values)
            or not isclose(row["hold"], mean(values), rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError(f"Incomplete or inconsistent confirmation result {key}")
        counts[key] = None if row["fallback"] else sum(round(v * n) for v in values) / (n * N)
    if counts.keys() != expected:
        raise ValueError("Missing confirmation results")
    return counts


def _read(root):
    plan = state.load(root)
    config = plan["config"]
    d, seeds = config.get("data_seed"), config["seeds"]
    if (
        config["study"] != "pendulum"
        or config["profile"] != "full"
        or config["confirm"]
        or type(d) is not int
        or not 0 < d < 2**31
        or d == 3321
        or len(seeds) != N
        or len(set(seeds)) != N
        or not all(type(s) is int and 0 < s < 2**31 for s in seeds)
        or plan["stages"] != pendulum.stages("full", seeds, data_seed=d)
    ):
        raise ValueError(f"Expected a fresh full pendulum run with five fit seeds at {root}")
    # Check every receipt and parent link, then re-hash all source metadata and
    # report files consumed here. No need to stream the hundreds of unused paths.
    verified = state.verify(root, plan, full=False, require_all=True)
    for task in ("data", "bank", "report"):
        receipt = read_json(state.marker(root, task))
        receipt.pop("checksum")
        if digest(receipt) != verified[task] or state.files(root / task) != receipt["files"]:
            raise ValueError(f"Files changed under {root / task}")
    cfg = pendulum.settings("full", d)
    source = read_json(root / "data/bank.json")
    bank = read_json(root / "bank/bank.json")
    _check_cases(bank)
    if (
        read_json(root / "data/teacher.json")["data_seed"] != d
        or bank["episodes"] != cfg["episodes"]
        or bank["split"] != cfg["split"]
        or bank["seed"] != cfg["eval_seed"]
        or bank["source_bank"] != source["bank_id"]
        or digest({k: v for k, v in bank.items() if k != "bank_id"}) != bank["bank_id"]
    ):
        raise ValueError(f"Unmatched demonstration or evaluation bank at {root}")
    resets = {(r["theta"], r["omega"]) for r in bank["cases"] if r["role"] == "clean"}
    protocol = digest([plan["software"], seeds])
    scores = _rates(read_json(root / "report/summary.json"), cfg)
    return d, protocol, read_json(root / "data/inputs.json")["d3"]["x"]["sha256"], resets, scores


def _contrast(banks, h, pool, scope, ref_pool="natural", ref="shooting"):
    left = [b[h, pool, "constrained", scope] for b in banks.values()]
    right = [b[h, ref_pool, ref, scope] for b in banks.values()]
    if None in left or None in right:
        return "— | — | BC fallback | — | —"
    deltas = [100 * (l - r) for l, r in zip(left, right, strict=True)]
    center = mean(deltas)
    half = t.ppf(0.975, N - 1) * stdev(deltas) / sqrt(N)
    return (
        f"{100 * mean(left):.2f} | {100 * mean(right):.2f} | {center:+.2f} | "
        f"[{center - half:+.2f}, {center + half:+.2f}] | {sum(x > 0 for x in deltas)}/{N}"
    )


def combine(roots):
    if len(roots) != N:
        raise ValueError("Expected five independent datasets")
    protocols, sources, resets, banks = set(), set(), set(), {}
    for root in roots:
        d, protocol, source, samples, rates = _read(root)
        protocols.add(protocol)
        if len(protocols) != 1:
            raise ValueError("Incompatible software or policy seeds across datasets")
        if d in banks or source in sources or len(samples) != 100 or samples & resets:
            raise ValueError("Repeated data seed, demonstration bank or evaluation reset")
        sources.add(source)
        resets.update(samples)
        banks[d] = rates
    lines = [
        "# Pendulum confirmation",
        "",
        (
            "Success requires all final 100 pre-action states within 8° of upright. The primary "
            "policy predicts 64 torques, executes four and uses all accepted labels. Disturbances "
            "occur at step 350, with 150 steps to recover and seven equally weighted radii."
        ),
        "",
        "| Dataset | Constrained PATCH (%) | CCIL-MS (%) | Difference (pp) |",
        "|---:|---:|---:|---:|",
    ]
    for d, rates in sorted(banks.items()):
        left = rates[64, "natural", "constrained", "late"]
        right = rates[64, "natural", "shooting", "late"]
        if left is None or right is None:
            lines.append(f"| {d} | — | — | BC fallback |")
        else:
            lines.append(
                f"| {d} | {100 * left:.2f} | {100 * right:.2f} | {100 * (left - right):+.2f} |"
            )
    lines += [
        "",
        (
            "Each dataset contributes one paired difference averaged over five shared policy seeds "
            "and 100 resets. Intervals use Student’s t with four degrees of freedom, conditional on "
            "these policy seeds. With only five independent datasets, the intervals are approximate. "
            "Secondary comparisons are descriptive. A BC fallback makes a contrast unavailable."
        ),
        "",
        (
            "| H | Pool | Challenge | Reference | PATCH (%) | Ref (%) | Difference (pp) "
            "| 95% interval | Datasets won |"
        ),
        "|---:|---|---|---|---:|---:|---:|---|---:|",
    ]
    for h in (64, 1):
        for pool in ("natural", "pairwise", "matched", "equal"):
            result = _contrast(banks, h, pool, "late", pool)
            lines.append(f"| {h} | {pool} | late | CCIL-MS | {result} |")
        result = _contrast(banks, h, "natural", "late", "control", "continued")
        lines.append(f"| {h} | natural | late | Continued BC | {result} |")
        for scope in scopes([]):
            if scope != "late":
                result = _contrast(banks, h, "natural", scope)
                lines.append(f"| {h} | natural | {scope} | CCIL-MS | {result} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=N, help="Five full runs excluding development")
    print(combine(parser.parse_args().runs))


if __name__ == "__main__":
    main()
