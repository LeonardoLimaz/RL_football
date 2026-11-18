"""Statistics across training seeds (Agarwal et al., 2021).

One seed is not a result: compare variants over the same seed set and report
the interquartile mean (IQM) with a bootstrap 95% interval over seeds.
Bootstrap resamples *seeds* (the unit of independent training), never games.
"""
import numpy as np


def iqm(values):
    """Mean of the middle 50% of the sorted values, with fractional edge weights."""
    x = np.sort(np.asarray(values, dtype=float).ravel())
    if x.size == 0:
        raise ValueError('IQM of an empty sample')
    n = x.size
    start, stop = n / 4, n - n / 4
    # Weight of sorted element i = overlap of [i, i+1] with [start, stop].
    edges = np.arange(n)
    weights = np.clip(np.minimum(edges + 1, stop) - np.maximum(edges, start), 0, 1)
    return float((x * weights).sum() / weights.sum())


def bootstrap_ci(values, statistic=iqm, n_boot=10000, confidence=0.95, seed=0):
    """Percentile bootstrap CI over seeds. Deterministic for a given ``seed``."""
    x = np.asarray(values, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    stats = np.array([statistic(rng.choice(x, size=x.size, replace=True)) for _ in range(n_boot)])
    tail = (1 - confidence) / 2 * 100
    return float(np.percentile(stats, tail)), float(np.percentile(stats, 100 - tail))


def summarize(values, n_boot=10000, seed=0):
    x = np.asarray(values, dtype=float).ravel()
    low, high = bootstrap_ci(x, n_boot=n_boot, seed=seed)
    return dict(n=int(x.size), iqm=iqm(x), mean=float(x.mean()), ci95=[low, high],
                min=float(x.min()), max=float(x.max()))


def paired_difference(a, b, n_boot=10000, seed=0):
    """IQM of per-seed differences a-b; requires the same seeds in the same order."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError('paired comparison needs the same seed set for both variants')
    return summarize(a - b, n_boot=n_boot, seed=seed)
