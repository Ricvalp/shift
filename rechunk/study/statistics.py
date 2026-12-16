"""Paired crossed-design inference for a fixed discrete disturbance distribution."""

from itertools import product
import numpy as np


def mean(x, axis=None):
    """Finite observations only, returning NaN for an empty stratum without warnings."""
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), n, out=np.full(np.shape(n), np.nan), where=n > 0)


def balanced(x):
    """Shape seed, reference, phase, grid cell, replicate, arm.
    Average draws, then the fixed grid, then observed phases within each reference,
    then references and seeds. Empty strata are reported separately.
    """
    for axis in (4, 3, 2, 1, 0):
        x = mean(x, axis=axis)
    return x


def bootstrap(x, n, key):
    """Paired rollouts within cells, independent resampling of seed and reference IDs.
    Requires all scheduled draws in observed strata. Never resample grid locations.
    """
    s, r, p, g, d, a = x.shape
    if min(s, r) < 2:
        raise ValueError("Population intervals require replicated seeds and references")
    masks = np.isfinite(x)
    if not np.all(masks == masks[:1, :, :, 0:1, 0:1, 0:1]):
        raise ValueError("Missingness must be by reference/phase only")
    if not masks[0, :, :, 0, 0, 0].any(1).all():
        raise ValueError("Reference without any observed phase")
    rng = np.random.default_rng(key)
    out = np.empty((n, a))
    # Avoid a resampled [10000, seed, ref, phase, grid, draw, policy] tensor.
    # Each occurrence of a sampled seed x reference gets fresh replicate indices.
    for start in range(0, n, 128):
        b = min(128, n - start)
        ss = rng.integers(s, size=(b, s))
        rr = rng.integers(r, size=(b, r))
        scores = np.zeros((b, a))
        for i, j in product(range(s), range(r)):
            si, rj = ss[:, i], rr[:, j]
            live = masks[0, rj, :, 0, 0, 0]
            idx = rng.integers(d, size=(b, p, g, d))
            sums = np.zeros((b, a))
            for k in range(d):
                sample = x[
                    si[:, None, None],
                    rj[:, None, None],
                    np.arange(p)[None, :, None],
                    np.arange(g)[None, None, :],
                    idx[..., k],
                    :,
                ]
                # Remove whole absent phases, preserving g*d for every observed phase.
                sums += np.where(live[:, :, None, None], sample, 0).sum(axis=(1, 2))
            scores += sums / (live.sum(1)[:, None] * g * d)
        out[start : start + b] = scores / (s * r)
    return out


def interval(reps):
    return {} if reps is None else dict(zip(("low95", "high95"), np.quantile(reps, [0.025, 0.975])))
