"""Pre-index EEG and plethysmography features and their paired kernel models."""

import itertools

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from .kernels import context_kernel, distance, ridge

FS = 125
EEG_BANDS = (0.5, 2, 4, 8, 12, 16, 25, 35, 48)
PLETH_BANDS = (0.1, 0.5, 1, 1.5, 2, 3, 6, 12)
EEG, PLETH, TEMPLATE = slice(0, 20), slice(20, 38), slice(38, 54)


def _history(time, values):
    t, x = np.asarray(time, float), np.asarray(values, float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or t.shape != (len(x),):
        raise ValueError("Expected one timestamp per waveform sample")
    if not np.all((t >= -30) & (t < 0)) or np.any(np.diff(t) <= 0):
        raise ValueError("Waveform times must increase within [-30, 0)")
    return t, x


def _spectral(time, values, bands, width, *, keep_amplitude):
    size = width * FS
    freq = np.fft.rfftfreq(size, 1 / FS)
    valid = (freq >= bands[0]) & (freq < bands[-1])
    bins = [(freq >= low) & (freq < high) for low, high in itertools.pairwise(bands)]
    rows, early = [], []
    for start in range(-30, 0, width):
        use = (time >= start) & (time < start + width)
        for channel in values[use].T:
            seen = np.isfinite(channel)
            t = time[use][seen]
            if len(t) < 0.7 * size or np.max(np.diff(t)) > 0.5:
                continue
            x = np.interp(start + np.arange(size) / FS, t, channel[seen])
            x -= np.median(x)
            scale = np.percentile(np.abs(x), 90)
            if scale < 1e-8:
                continue
            x = np.clip(x / scale, -4, 4)
            energy = np.abs(np.fft.rfft(np.hanning(size) * x)) ** 2
            total = energy[valid].sum()
            if total < 1e-9:
                continue
            energy /= total
            prob = energy[valid]
            rows.append(
                [
                    *(np.log(1e-7 + energy[mask].sum()) for mask in bins),
                    -(prob * np.log(prob + 1e-12)).sum() / np.log(len(prob)),
                    freq[valid][prob.argmax()],
                    np.std(np.diff(x)) / max(1e-9, np.std(x)),
                    np.log(scale),
                ]
            )
            early.append(start < -15)

    if not rows:
        return np.full(len(bins) + 11 + int(keep_amplitude), np.nan)
    rows, early = np.asarray(rows), np.asarray(early)
    features = np.median(rows, axis=0).tolist()
    if not keep_amplitude:
        features.pop()
    for series in rows[:, [-1, -4, -2, -3]].T:
        trend = np.nan
        if early.any() and (~early).any():
            trend = np.median(series[~early]) - np.median(series[early])
        features.extend((series.std(), trend))
    return np.array(features)


def _pulse_template(time, values):
    blank = np.full(16, np.nan)
    seen = np.isfinite(values)
    time, values = time[seen], values[seen]
    if len(time) < 1000:
        return blank
    if abs(np.median(np.diff(time)) - 1 / FS) >= 1e-4:
        raise ValueError("Expected a 125 Hz plethysmogram")
    grid = np.arange(-30 * FS, 0) / FS
    raw = np.interp(grid, time, values)
    i = np.searchsorted(time, grid)
    nearby = (
        np.minimum(
            abs(grid - time[i.clip(0, len(time) - 1)]),
            abs(grid - time[(i - 1).clip(0, len(time) - 1)]),
        )
        < 0.024
    )
    scale = np.ptp(np.percentile(raw[nearby], [5, 95]))
    if scale < 1e-7:
        return blank
    normalized = (raw - np.median(raw[nearby])) / scale
    sos = butter(3, [0.4, 8.0], btype="bandpass", fs=FS, output="sos")
    signal = sosfiltfilt(sos, normalized)
    usable = minimum_filter1d(nearby.astype(int), size=51) > 0
    peaks, _ = find_peaks(signal, distance=int(0.33 * FS), prominence=0.22)
    peaks = peaks[usable[peaks]]
    if len(peaks) < 6:
        return blank
    feet = [a + np.argmin(signal[a:b]) for a, b in itertools.pairwise(peaks)]
    beats, periods = [], []
    for left, peak, right in zip(feet[:-1], peaks[1:-1], feet[1:]):
        duration = (right - left) / FS
        if not 0.35 <= duration <= 1.8 or not left + 4 < peak < right - 4:
            continue
        if not usable[left : right + 1].all():
            continue
        pulse = signal[left : right + 1] - np.linspace(
            signal[left], signal[right], right - left + 1
        )
        amplitude = pulse[peak - left]
        if amplitude <= 0.12:
            continue
        beats.append(
            np.interp(
                np.linspace(0, 1, 64), np.linspace(0, 1, len(pulse)), pulse / amplitude
            )
        )
        periods.append(duration)
    if len(beats) < 5:
        return blank

    beats = np.asarray(beats)
    centered = beats - beats.mean(axis=1, keepdims=True)
    centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-9)
    reference = np.median(centered, axis=0)
    reference /= max(1e-9, np.linalg.norm(reference))
    good = (centered @ reference >= 0.8) & (
        abs(np.asarray(periods) / np.median(periods) - 1) < 0.4
    )
    if good.sum() < 5:
        return blank
    return np.median(beats[good], axis=0)[2::4]


def waveform_features(eeg_time, eeg, pleth_time, pleth):
    """Return 20 EEG summaries, 18 pleth summaries and a 16-point pulse template."""
    te, eeg = _history(eeg_time, eeg)
    tp, pleth = _history(pleth_time, pleth)
    if pleth.shape[1] != 1:
        raise ValueError("Expected a single plethysmogram channel")
    return np.concatenate(
        (
            _spectral(te, eeg, EEG_BANDS, 5, keep_amplitude=True),
            _spectral(tp, pleth, PLETH_BANDS, 10, keep_amplitude=False),
            _pulse_template(tp, pleth[:, 0]),
        )
    )


def recording_weights(recordings, given):
    """Square-root scoring weights rescaled to mean one for ridge fitting."""
    weights = np.zeros(len(recordings))
    for group in (given, ~given):
        if not group.any():
            raise ValueError("Physiology fitting needs both dose groups in training")
        ids, inverse, count = np.unique(
            recordings[group], return_inverse=True, return_counts=True
        )
        weights[group] = 1 / (2 * len(ids) * count[inverse])
    weights = np.sqrt(weights)
    return weights / weights.mean()


def physiology_experts(doses, log_pk, levels, signals, labels, recordings):
    """Fit matched core, paired EEG/pleth, and pulse-augmented models."""
    n = len(labels)
    weights = recording_weights(recordings, doses[:n, 0] > 0)
    core = context_kernel(doses, log_pk, levels, n, signature=False)

    def similarity(block):
        return np.exp(-distance(signals[:, block], n, signature=False))

    pair = similarity(PLETH) + similarity(EEG)
    joint = core * (0.65 + 0.35 * pair / 2)
    template = core * (0.65 + 0.35 * (pair + similarity(TEMPLATE)) / 3)
    return tuple(ridge(k, labels, weights) for k in (core, joint, template))
