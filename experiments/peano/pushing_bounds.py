"""Fixed training disturbances and label pools for constrained planar pushing."""

from rechunk.io import seed

PULSES = (25, 50, 80)  # Maximum requested assisted perturbation in mm/s.
PRIMARY = {"lift": "PATCH", "constrained": "Constrained PATCH", "shooting": "CCIL-MS"}

# Both PATCH variants against shooting on their own pairwise intersections.
# Constrained and ordinary PATCH agree by construction on ordinary successes.
MATCHED = {
    "lift": ("Shared PATCH", "CCIL-MS with PATCH"),
    "constrained": ("Shared constrained PATCH", "CCIL-MS with constrained PATCH"),
}
EQUAL = {m: f"Equal {p}" for m, p in PRIMARY.items()}
# Confirmation-only clean-target controls on the constrained teacher's support.
COPIES = {"duplicate": "Duplicate expert", "copy": "Copied commands"}
# Policy -> (source of training actions, teachers used for selection).
POOLS = {p: (m, (m,)) for m, p in PRIMARY.items()}
for method, (left, right) in MATCHED.items():
    POOLS[left] = (method, (method, "shooting"))
    POOLS[right] = ("shooting", (method, "shooting"))
POOLS.update({p: (m, tuple(PRIMARY)) for m, p in EQUAL.items()})


def select_ids(task, accepted):
    """Select by proposal identity only. Scalar outcomes never enter this function."""
    if task["policy"] in COPIES.values():
        method, required = "constrained", ("constrained",)
    elif task["policy"] == "Direct":
        method, required = "direct", ("direct",)
    else:
        method, required = POOLS[task["policy"]]
    if task["method"] != method or set(required) != set(accepted):
        raise ValueError("Wrong constrained pushing pool")
    if task["policy"] in EQUAL.values():
        n = min(map(len, accepted.values()))

        # One preassigned priority per fit and ID, shared across teachers and radii.
        # Restore journal order after sampling without replacement.
        def priority(i):
            return seed("pushing-equal-count", task["seed"], i), i

        return sorted(sorted(accepted[method], key=priority)[:n])
    return sorted(set.intersection(*(set(accepted[m]) for m in required)))


def bank_name(pulse_mm):
    return "proposals.json" if pulse_mm is None else f"proposals-r{pulse_mm:03d}.json"


def check_banks(banks, k, limit, *, pulses=PULSES):
    """Verify pairing after serialization. Measure actual changes after saturation."""
    import numpy as np

    if set(banks) != set(pulses):
        raise ValueError("Missing or unexpected pushing radius")
    result = []
    reference = None
    for radius in pulses:
        bank = banks[radius]
        raw = np.asarray([s["requested"] for s in bank])
        applied = np.asarray([s["prefix"] for s in bank])
        if (
            not bank
            or len(bank) % 2
            or raw.shape != (len(bank), k, 2)
            or not np.isfinite(raw).all()
            or not np.array_equal(applied, np.clip(raw, -limit, limit))
        ):
            raise ValueError("Invalid requested or applied commands")
        natural = raw[::2]
        offsets = (raw[1::2] - natural) / (radius / 1000)
        if not np.allclose(offsets, offsets[:, :1], rtol=0, atol=1e-13) or np.any(
            np.linalg.norm(offsets, axis=-1) > 1 + 1e-13
        ):
            raise ValueError("Invalid pushing pulse duration or magnitude")
        if reference is None:
            reference = natural, offsets
        elif not np.array_equal(reference[0], natural) or not np.allclose(
            offsets, reference[1], rtol=0, atol=1e-13
        ):
            raise ValueError("Unpaired learner commands or pulse directions across radii")
        result.append(
            {
                "pulse_mm": radius,
                "pairs": len(natural),
                "requested_mm_s": float(np.linalg.norm(raw[1::2] - natural, axis=-1).mean() * 1000),
                "applied_mm_s": float(
                    np.linalg.norm(applied[1::2] - applied[::2], axis=-1).mean() * 1000
                ),
                "clipped_natural": int(np.any(applied[::2] != natural, axis=(1, 2)).sum()),
                "clipped_assisted": int(np.any(applied[1::2] != raw[1::2], axis=(1, 2)).sum()),
            }
        )
    return result
