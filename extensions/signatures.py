"""Dose-specific pEEG experts built from increments and signed areas."""

import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier

from .kernels import context_kernel, distance, ridge

GROUPS = (
    ("abs_subdelta", "abs_delta1", "abs_delta2"),
    ("abs_alpha",),
    ("abs_beta1", "abs_beta2", "abs_gamma"),
    ("sync_subdelta", "sync_delta1", "sync_delta2"),
    ("sync_alpha",),
    ("MF", "SEF95"),
    ("PE31", "PE32", "PE61"),
)


def medians(x, axis):
    """Preserve missingness for slices with no finite observations."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=axis)


def tree_probabilities(x, labels, classes, *, path_features=None):
    """Impute from training rows and retain a fixed class order across folds."""
    n = len(labels)
    known = np.isfinite(x)
    center = np.nan_to_num(medians(x[:n], axis=0))
    observed = known[:, ~known[:n].all(axis=0)]
    matrix = np.where(known, x, center)
    if path_features is None:
        matrix = np.column_stack((matrix, observed))
        trees, leaf = 160, 5
    else:
        matrix = np.column_stack((matrix, ~observed, path_features))
        trees, leaf = 300, 6
    forest = ExtraTreesClassifier(
        n_estimators=trees,
        min_samples_leaf=leaf,
        max_features=1.0,
        random_state=42,
        n_jobs=1,
    )
    forest.fit(matrix[:n], labels)
    result = np.zeros((len(x) - n, classes))
    result[:, forest.classes_] = forest.predict_proba(matrix[n:])
    return result


def _normalize(peeg, n):
    observed = np.isfinite(peeg)
    train = np.where(observed[:n], peeg[:n], np.nan)
    if not observed[:n].any(axis=(0, 1)).all():
        raise ValueError("Every pEEG channel needs a finite training observation")
    low, center, high = np.nanpercentile(train, [25, 50, 75], axis=(0, 1))
    scale = np.where(high - low > 1e-8, high - low, 1.0)
    filled = np.where(observed, np.clip((peeg - center) / scale, -6, 6), np.nan)
    levels = medians(filled, axis=1)
    time = np.arange(peeg.shape[1])
    for i, j in zip(*np.where(~observed.all(axis=1))):
        seen = observed[i, :, j]
        series = filled[i, :, j]
        series[:] = np.interp(time, time[seen], series[seen]) if seen.any() else 0.0
    return levels, filled


def _areas(left, increments):
    cross = np.einsum("bti,btj->bij", left, increments, optimize=True)
    i, j = np.triu_indices(left.shape[2], k=1)
    return (cross[:, i, j] - cross[:, j, i]) / 2


def grouped_terms(path):
    """Compute increments, time areas, pairwise areas and lead–lag variation."""
    path = path - path[:, :1]
    increments = np.diff(path, axis=1)
    midpoint = (path[:, 1:] + path[:, :-1]) / 2
    clock = np.linspace(0, 1, path.shape[1])[None, :, None]
    time_area = (
        ((clock[:, 1:] + clock[:, :-1]) * increments / 2).sum(axis=1)
        - (np.diff(clock, axis=1) * midpoint).sum(axis=1)
    ) / 2
    return np.column_stack(
        (
            increments.sum(axis=1),
            time_area,
            _areas(midpoint, increments),
            (increments**2).sum(axis=1) / 2,
        )
    )


def _pca_terms(filled, n):
    rows, seconds, channels = filled.shape
    pca = PCA(n_components=6, whiten=True, svd_solver="full")
    pca.fit(filled[:n].reshape(-1, channels))
    scores = pca.transform(filled.reshape(-1, channels)).reshape(rows, seconds, 6)
    clock = np.broadcast_to(
        np.linspace(0, 1, seconds)[None, :, None], (rows, seconds, 1)
    )
    path = np.concatenate((clock, np.clip(scores, -6, 6)), axis=2)

    increments, areas = [], []
    # Adjacent windows share the boundary point so every step is represented.
    for window in (slice(None), slice(0, 16), slice(15, None)):
        p = path[:, window]
        increments.append(p[:, -1, 1:] - p[:, 0, 1:])
        areas.append(_areas(p[:, :-1] - p[:, :1], np.diff(p, axis=1)))
    return np.column_stack(increments), np.column_stack(areas)


def signature_experts(peeg, doses, log_pk, labels, columns):
    """Fit both experts on every training row, before dose-specific routing."""
    n = len(labels)
    levels, filled = _normalize(peeg, n)
    grouped = np.stack(
        [
            filled[:, :, [columns.index(c) for c in group]].mean(axis=2)
            for group in GROUPS
        ],
        axis=-1,
    )
    static = np.column_stack((np.log1p(doses.astype(float)), log_pk, levels))
    positive = tree_probabilities(
        static, labels, 5, path_features=grouped_terms(grouped)
    )

    increments, areas = _pca_terms(filled, n)
    core = context_kernel(doses, log_pk, np.median(filled, axis=1), n, signature=True)
    shape = 0.4 * distance(increments, n, signature=True) + 0.6 * distance(
        areas, n, signature=True
    )
    zero = ridge(core * (0.6 + 0.4 * np.exp(-shape)), labels)
    return positive, zero
