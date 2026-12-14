"""Synthetic checks for split isolation, features and held-out probability fusion."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from extensions import (
    AuxiliaryPredictions,
    Episodes,
    decode_levels,
    fit_auxiliaries,
    pk_covariates,
    waveform_features,
)
from extensions.kernels import project
from extensions.physiology import recording_weights
from extensions.signatures import grouped_terms


class FeatureTests(unittest.TestCase):
    def test_signed_area_and_lead_lag(self):
        path = np.array([[[0, 0], [1, 0], [1, 1]]], dtype=float)
        expected = [[1, 1, -0.25, 0.25, 0.5, 0.5, 0.5]]
        assert_allclose(grouped_terms(path), expected)
        assert_allclose(grouped_terms(path + 23), expected)
        self.assertAlmostEqual(grouped_terms(path[:, ::-1])[0, 4], -0.5)

    def test_pk_training_statistics(self):
        train = np.expm1([[1, 2, 3, 4], [3, 2, 5, 6]])
        test = np.expm1([[2, 2, np.nan, 20]])
        a, b = pk_covariates(train, test)
        assert_allclose(a, [[-1, 0, -1, -1], [1, 0, 1, 1]], atol=1e-6)
        assert_allclose(b, [[0, 0, 0, 8]], atol=1e-6)

    def test_spectral_peaks_and_template(self):
        time = np.arange(-3750, 0) / 125
        eeg = np.sin(2 * np.pi * 10 * time)
        pleth = np.sin(2 * np.pi * 1.2 * time)
        x = waveform_features(time, eeg, time, pleth)
        self.assertEqual(x.shape, (54,))
        self.assertTrue(np.isfinite(x).all())
        assert_allclose(x[[9, 28]], [10, 1.2])
        self.assertGreater(np.ptp(x[-16:]), 0.8)
        shifted = waveform_features(time, eeg, time, 2 * pleth + 10)
        assert_allclose(x, shifted, atol=1e-8)

    def test_unusable_and_future_signals(self):
        self.assertTrue(np.isnan(waveform_features([], [], [], [])).all())
        time = np.arange(-3750, 0) / 125
        flat = np.ones_like(time)
        self.assertTrue(np.isnan(waveform_features(time, flat, time, flat)).all())
        with self.assertRaisesRegex(ValueError, "Waveform times"):
            waveform_features([0], [1], [], [])

    def test_recording_weights(self):
        ids = np.array(["a", "a", "b", "b", "b"])
        given = np.array([True, True, True, False, False])
        w = recording_weights(ids, given)
        self.assertAlmostEqual(w.mean(), 1.0)
        mass = w**2 / (w**2).sum()
        assert_allclose(mass, [0.125, 0.125, 0.25, 0.25, 0.25])


class FusionTests(unittest.TestCase):
    def test_dose_routing_and_correction(self):
        neural, tree, pos, zero, template = np.repeat(np.eye(5)[:, None, :], 2, axis=1)
        aux = AuxiliaryPredictions(np.array([1, 0]), tree, pos, zero, None, None)
        assert_allclose(
            aux.fuse(neural),
            [
                [0.5625, 0.1875, 0.25, 0, 0],
                [0.375, 0.125, 0, 0.5, 0],
            ],
        )
        corrected = replace(aux, physiology=(neural, tree, template))
        assert_allclose(
            corrected.fuse(neural),
            [
                [0.3125, 0.4375, 0.25, 0, 0],
                [0.09375, 0.28125, 0, 0.375, 0.25],
            ],
        )

    def test_cumulative_projection(self):
        raw = np.array([[0.2, -0.5, 0.8, 0.6, -0.1]])
        assert_allclose(project(raw), [[0.2, 0, 0.3, 0.5, 0]])

    def test_threshold_equality_and_label_offset(self):
        p = np.array([[0.475, 0.025, 0, 0, 0.5]] * 2 + [[0, 0, 0, 0, 1]])
        assert_array_equal(decode_levels(p, [2, 0, 0]), [1, 2, 5])
        with self.assertRaises(ValueError):
            decode_levels(2 * p, [2, 0, 0])


def episodes(seed, rows):
    rng = np.random.default_rng(seed)
    peeg = rng.normal(size=(rows, 30, 40))
    peeg[0] = np.nan
    peeg[1, 5:10, 2] = np.nan
    doses = rng.uniform(size=(rows, 9))
    doses[::2, 0] = 0
    doses[0, 2] = np.nan
    pk = rng.uniform(size=(rows, 4))
    signals = rng.normal(size=(rows, 54))
    signals[0, 38:] = np.nan
    return Episodes(np.arange(rows) // 3 + seed * 100, peeg, doses, pk, signals)


class SplitTests(unittest.TestCase):
    def test_fit_and_heldout_independence(self):
        train, test = episodes(1, 36), episodes(2, 6)
        levels = np.arange(36) % 5
        directions = 2 * (np.arange(36) % 2)
        a = fit_auxiliaries(train, test, levels, directions)
        self.assertEqual(a.direction.shape, (6, 3))
        assert_array_equal(a.direction[:, 1], 0)
        p = a.fuse(np.full((6, 5), 0.2))
        self.assertEqual(p.shape, (6, 5))
        self.assertTrue((p >= 0).all())
        assert_allclose(p.sum(axis=1), 1)

        for block in (test.peeg, test.doses, test.pk, test.signals):
            block[-1] = 1e5
        b = fit_auxiliaries(train, test, levels, directions)
        for expert in ("tree", "positive", "zero", "direction"):
            assert_allclose(
                getattr(a, expert)[:-1], getattr(b, expert)[:-1], atol=1e-12
            )
        for x, y in zip(a.physiology, b.physiology, strict=True):
            assert_allclose(x[:-1], y[:-1], atol=1e-12)

    def test_recording_overlap_and_bad_inputs(self):
        train, test = episodes(1, 12), episodes(2, 4)
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_auxiliaries(train, train, np.zeros(12, int))
        with self.assertRaisesRegex(ValueError, "integer target"):
            fit_auxiliaries(train, test, np.full(12, 5))
        with self.assertRaisesRegex(ValueError, "both partitions"):
            fit_auxiliaries(train, replace(test, signals=None), np.zeros(12, int))


if __name__ == "__main__":
    unittest.main()
