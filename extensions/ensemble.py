"""Fit auxiliary experts on one grouped split and fuse their held-out outputs."""

from dataclasses import dataclass

import numpy as np

from .kernels import project
from .physiology import physiology_experts
from .signatures import medians, signature_experts, tree_probabilities

DIRECTIONS = ("more_responsive", "unchanged", "less_responsive")
PEEG_COLUMNS = (
    "abs_subdelta",
    "abs_delta1",
    "abs_delta2",
    "abs_theta",
    "abs_alpha",
    "abs_beta1",
    "abs_beta2",
    "abs_gamma",
    "rel_subdelta",
    "rel_delta1",
    "rel_delta2",
    "rel_theta",
    "rel_alpha",
    "rel_beta1",
    "rel_beta2",
    "rel_gamma",
    "sync_subdelta",
    "sync_delta1",
    "sync_delta2",
    "sync_theta",
    "sync_alpha",
    "sync_beta1",
    "sync_beta2",
    "sync_gamma",
    "MF",
    "SEF95",
    "WSMF30",
    "WSMF49",
    "PE31",
    "PE32",
    "PE61",
    "SFS",
    "CFS",
    "PFS",
    "WSMF_Klimpel",
    "MF_Jordan",
    "SEF95_Jordan",
    "WSMF30_16",
    "WSMF49_16",
    "WSMF_Klimpel_16",
)


@dataclass(frozen=True)
class Episodes:
    """Aligned arrays of pre-index observations and raw index-time covariates."""

    recordings: np.ndarray
    peeg: np.ndarray
    doses: np.ndarray
    pk: np.ndarray
    signals: np.ndarray | None = None

    def validate(self, columns):
        n = self.peeg.shape[0]
        if not n or self.peeg.shape != (n, 30, len(columns)):
            raise ValueError("Expected nonempty pEEG of shape (episodes, 30, channels)")
        if self.recordings.shape != (n,) or any(
            value is None or str(value).strip() in ("", "nan")
            for value in self.recordings
        ):
            raise ValueError("Expected one recording identifier per episode")
        if self.doses.shape != (n, 9) or self.pk.shape != (n, 4):
            raise ValueError(
                "Expected nine dose features and four raw PK states per episode"
            )
        if (
            not np.isfinite(self.doses[:, 0]).all()
            or (self.doses < 0).any()
            or (self.pk < 0).any()
        ):
            raise ValueError(
                "Current dose must be finite and dose and PK features nonnegative"
            )
        if self.signals is not None and self.signals.shape != (n, 54):
            raise ValueError("Expected one row of 54 waveform features per episode")


def pk_covariates(train, heldout):
    """Standardize four raw PK states using training-only log-state statistics."""
    train, heldout = np.asarray(train, float), np.asarray(heldout, float)
    for x in (train, heldout):
        if x.ndim != 2 or x.shape[1] != 4 or np.any(x < 0):
            raise ValueError("Expected raw, nonnegative x1, x2, x3 and xeo columns")
    if not np.isfinite(train).any(axis=0).all():
        raise ValueError("Every PK state needs a finite training observation")
    logged = np.log1p(np.where(np.isfinite(train), train, np.nan))
    center = np.nanmean(logged, axis=0)
    scale = np.maximum(np.nanstd(logged, axis=0), 1e-6)

    def transform(raw):
        z = (np.log1p(raw) - center) / scale
        return np.where(np.isfinite(raw), np.clip(z, -8, 8), 0.0).astype(np.float32)

    return transform(train), transform(heldout)


def _probabilities(prob, n):
    prob = np.asarray(prob, float)
    if (
        prob.shape != (n, 5)
        or not np.isfinite(prob).all()
        or np.any(prob < 0)
        or not np.allclose(prob.sum(axis=1), 1.0, rtol=0, atol=1e-5)
    ):
        raise ValueError(
            "Expected one five-class probability distribution per held-out row"
        )
    return prob


def decode_levels(prob, dose):
    """Decode external grades 1 through 5 with the two index-dose thresholds."""
    dose = np.asarray(dose, float)
    if dose.ndim != 1 or not np.isfinite(dose).all() or np.any(dose < 0):
        raise ValueError("Expected a vector of nonnegative, finite index doses")
    cdf = _probabilities(prob, len(dose)).cumsum(axis=1)[:, :4]
    threshold = np.where(dose > 0, 0.475, 0.5)
    return 1 + (cdf < threshold[:, None]).sum(axis=1)


@dataclass(frozen=True)
class AuxiliaryPredictions:
    """One set of aligned expert probabilities for reuse with neural predictions."""

    dose: np.ndarray
    tree: np.ndarray
    positive: np.ndarray
    zero: np.ndarray
    direction: np.ndarray | None
    physiology: tuple[np.ndarray, np.ndarray, np.ndarray] | None

    def fuse(self, neural):
        """Fuse five-class neural probabilities in held-out episode order."""
        neural = _probabilities(neural, len(self.dose))
        base = 0.75 * neural + 0.25 * self.tree
        given = self.dose[:, None] > 0
        mixed = np.where(
            given, 0.75 * base + 0.25 * self.positive, 0.5 * base + 0.5 * self.zero
        )
        if self.physiology is None:
            return mixed
        control, joint, template = self.physiology
        adjusted = project(mixed + 0.25 * (joint - control))
        return np.where(given, adjusted, 0.75 * adjusted + 0.25 * template)


def _labels(y, n, classes):
    y = np.asarray(y)
    if y.shape != (n,) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= classes)):
        raise ValueError(
            f"Expected one integer target in [0, {classes - 1}] per training episode"
        )
    return y


def fit_auxiliaries(train, heldout, levels, directions=None, *, columns=PEEG_COLUMNS):
    """Fit on one training fold and predict a disjoint set of recordings."""
    columns = tuple(columns)
    if len(set(columns)) != len(columns) or set(columns) != set(PEEG_COLUMNS):
        raise ValueError("Expected each of the 40 pEEG channels exactly once")
    train.validate(columns)
    heldout.validate(columns)
    if set(train.recordings) & set(heldout.recordings):
        raise ValueError("Training and held-out recordings overlap")
    if (train.signals is None) != (heldout.signals is None):
        raise ValueError("Supply waveform features for both partitions or neither")
    n = len(train.recordings)
    levels = _labels(levels, n, 5)
    if directions is not None:
        directions = _labels(directions, n, 3)

    peeg = np.concatenate((train.peeg, heldout.peeg)).astype(np.float32)
    doses = np.concatenate((train.doses, heldout.doses)).astype(float)
    pk = np.concatenate((train.pk, heldout.pk)).astype(float)
    log_pk = np.log1p(pk)
    raw_dose = doses.astype(np.float32)
    tree = tree_probabilities(raw_dose, levels, 5)
    positive, zero = signature_experts(
        peeg, raw_dose, log_pk.astype(np.float32), levels, columns
    )
    direction = physiology = None
    if directions is not None or train.signals is not None:
        med = medians(peeg.astype(float), axis=1)
        if directions is not None:
            matrix = np.column_stack((raw_dose, pk, med))
            direction = tree_probabilities(matrix, directions, 3)
        if train.signals is not None:
            signals = np.concatenate((train.signals, heldout.signals)).astype(float)
            physiology = physiology_experts(
                doses, log_pk, med, signals, levels, train.recordings
            )
    return AuxiliaryPredictions(
        doses[n:, 0], tree, positive, zero, direction, physiology
    )
