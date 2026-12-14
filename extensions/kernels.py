"""Fold-local distance scaling and ordinal kernel ridge regression."""

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist


def project(scores):
    """Clip the first four cumulative sums, enforce order, and difference."""
    cdf = np.clip(scores.cumsum(axis=1)[:, :4], 0.0, 1.0)
    return np.diff(np.maximum.accumulate(cdf, axis=1), axis=1, prepend=0.0, append=1.0)


def distance(x, n, *, signature):
    """Squared distances from all rows to the first n training rows."""
    x = np.where(np.isfinite(x), x, np.nan)
    keep = np.isfinite(x[:n]).any(axis=0)
    if signature and not keep.all():
        raise ValueError("A signature input has no observations in the training fold")
    x = x[:, keep]
    if x.shape[1] == 0:
        return np.zeros((len(x), n))

    cutoff, limit, floor = (1e-6, 5, 1e-8) if signature else (1e-7, 4, 1e-6)
    low, center, high = np.nanpercentile(x[:n], [25, 50, 75], axis=0)
    scale = np.where(high - low > cutoff, high - low, 1.0)
    missing = ~np.isfinite(x)
    z = np.where(missing, 0.0, np.clip((x - center) / scale, -limit, limit))
    flags = missing[:, missing[:n].any(axis=0)]
    z = np.column_stack((z, flags))
    squared = cdist(z, z[:n], metric="sqeuclidean")
    return squared / max(np.median(squared[:n]), floor)


def context_kernel(doses, log_pk, levels, n, *, signature):
    """Combine covariate distances with a dose-group mismatch penalty."""

    def block(x):
        return distance(x, n, signature=signature)

    given = doses[:, 0] > 0
    core = (1.5 * block(np.log1p(doses)) + block(log_pk) + block(levels)) / 3.5
    core += 0.7 * (given[:, None] != given[None, :n])
    return np.exp(-core / 1.5)


def ridge(kernel, labels, weights=None):
    """Fit on the square training block and predict its held-out rows."""
    n = len(labels)
    targets = np.eye(5)[labels]
    prior = np.average(targets, axis=0, weights=weights)
    system = kernel[:n].copy()
    system.flat[:: n + 1] += 1.0 if weights is None else 1.0 / weights
    coefficients = solve(system, targets - prior, assume_a="pos")
    return project(prior + kernel[n:] @ coefficients)
