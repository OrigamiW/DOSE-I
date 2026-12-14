"""Synthetic checks for flow matching, fold isolation and ordinal inference."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from numpy.testing import assert_allclose, assert_array_equal

from dose.data import L, Windows
from dose.models import (
    D,
    FlowRNN,
    SedationRNN,
    decisions,
    generate,
    hungarian_noise,
    probabilities,
)
from dose.training import fit, fm_sample_weights, official_score, prepare


def windows():
    def paths(*values):
        return np.repeat(np.array(values, np.float32)[:, None, None], L, axis=1)

    drug = np.zeros((4, D // 2), dtype=np.float32)
    drug[:, 0] = [0, 1, 3, 100]
    drug[:, 2] = np.nan
    y = paths(4, 5, 6, 13)
    y[1, 0, 0] = np.nan
    return Windows(
        x=paths(1, 2, 3, 12),
        y=y,
        drug=drug,
        record_ids=np.array(["A", "A", "B", "C"]),
        folds=np.array([0, 0, 1, 2]),
        level=np.arange(4),
        direction=np.arange(4) % 3,
        extra_x=paths(14, 7),
        extra_y=paths(15, 8),
        extra_drug=np.full((2, D // 2), np.nan, np.float32),
        extra_ids=np.array(["C", "A"]),
        features=["signal"],
    )


class TrainingTests(unittest.TestCase):
    def test_known_mass_balanced_and_unknown_mass_preserved(self):
        w = fm_sample_weights(np.array([3, 0, 0, 0, np.nan, np.nan]))
        assert_allclose(w, [1 / 3, 1 / 9, 1 / 9, 1 / 9, 1 / 6, 1 / 6])
        for bad in ([], [0, np.nan], [1], [0, 1, -1], [0, 1, np.inf]):
            with self.subTest(doses=bad), self.assertRaises(ValueError):
                fm_sample_weights(np.array(bad))

    def test_fold_statistics_and_complete_future_filter(self):
        data = windows()
        tr = np.flatnonzero(data.folds != 2)
        pool, past, doses, stats, dstats, current = prepare(data, tr, "cpu")
        # Training histories, then paired histories and complete futures.
        # The nine constant windows have levels 1, 2, 3, 1, 3, 7, 4, 6, 8.
        assert_allclose(stats, [[3], [4]])
        assert_allclose(
            [dstats[0][0], dstats[1][0]], np.log(2) * np.array([1, np.sqrt(2 / 3)])
        )
        assert_array_equal(current, [0, 3, np.nan])
        assert_allclose(pool[0][:, 0, 0], [-0.5, 0, 1])
        assert_allclose(pool[1][:, 0, 0], [0.25, 0.75, 1.25])
        assert_array_equal(pool[2][-1], np.zeros(D))
        assert_array_equal(doses[:, [2, D // 2 + 2]], np.zeros((4, 2)))
        self.assertEqual(past.shape, (4, 2, L))

        for x in (data.x, data.y, data.drug):
            x[3] = 1e6
        for x in (data.extra_x, data.extra_y, data.extra_drug):
            x[0] = 1e6
        changed, p, d, *rest = prepare(data, tr, "cpu")
        for before, after in zip(pool, changed, strict=True):
            torch.testing.assert_close(before, after)
        torch.testing.assert_close(past[tr], p[tr])
        torch.testing.assert_close(doses[tr], d[tr])
        assert_array_equal(rest[0], stats)
        assert_array_equal(rest[1], dstats)
        assert_array_equal(rest[2], current)

    def test_split_and_budget_guards(self):
        data = windows()
        with self.assertRaisesRegex(ValueError, "separate recordings"):
            fit(data, [0, 2], [1])
        with self.assertRaisesRegex(ValueError, "positive"):
            fit(data, [0, 2], fm_steps=0)

    def test_recording_then_dose_balanced_score(self):
        data = SimpleNamespace(
            record_ids=np.array(["A", "A", "B", "A", "A", "A", "C"]),
            drug=np.array([[0], [0], [0], [1], [2], [1], [1]]),
            level=np.array([0, 1, 4, 2, 4, 3, 0]),
        )
        # Zero-dose recording means are 1 and 4. The positive-dose mean is 1.
        idx = np.array([2, 0, 1, 3, 4, 5])
        pred = np.array([1, 1, 4, 3, 4, 2])
        self.assertAlmostEqual(official_score(data, idx, pred), 1.75)
        with self.assertRaises(ValueError):
            official_score(data, idx, pred[:-1])


class ToyFlow(torch.nn.Module):
    def forward(self, z, t, past, drug):
        return past[:, :1] + drug[:, :1, None] + t[:, None, None]


class ToyHead(torch.nn.Module):
    def forward(self, future, past, drug):
        return future[:, 0, :5] + past[:, 0, :5], drug[:, :3]


class ModelTests(unittest.TestCase):
    def test_context_changes_hungarian_assignment(self):
        noise = torch.tensor([0.0, 1.0, 2.0])[:, None, None]
        future = noise[[2, 0, 1]]
        context = noise.flatten(1)
        for strength, expected in [(0, future), (10, noise)]:
            paired = hungarian_noise(noise, future, context, strength)
            torch.testing.assert_close(paired, expected)
        paired = hungarian_noise(noise, future, torch.zeros_like(context), 1)
        torch.testing.assert_close(paired, future)

    def test_recurrent_shapes_and_separate_history_branch(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(42)
            flow = FlowRNN({"width": 8, "depth": 1, "dropout": 0}, features=2)
            head = SedationRNN(features=2)
            x, past, drug = (
                torch.randn(2, 2, L),
                torch.randn(2, 4, L),
                torch.randn(2, D),
            )
            velocity = flow(x, torch.tensor([0.0, 0.5]), past, drug)
            self.assertEqual(velocity.shape, x.shape)
            self.assertTrue(torch.isfinite(velocity).all())
            levels, changes = head(x, past, drug)
            self.assertEqual(levels.shape, (2, 5))
            self.assertEqual(changes.shape, (2, 3))
            new_levels, new_changes = head(x, -past, drug)
            torch.testing.assert_close(new_levels, levels)
            self.assertFalse(torch.allclose(new_changes, changes))

    def test_euler_time_grid_and_draw_order_across_batches(self):
        flow = ToyFlow()
        past, drug = torch.zeros(3, 2, L), torch.zeros(3, D)
        noise = generate(flow, past, drug, draws=43, seed=7, ode_steps=1)
        self.assertEqual(noise.shape, (3, 43, 1, L))
        self.assertFalse(torch.equal(noise, generate(flow, past, drug, 43, 8, 1)))
        past[:, 0] = torch.arange(3)[:, None]
        drug[:, 0] = torch.tensor([1.0, 2.0, 3.0])
        paths = generate(flow, past, drug, draws=43, seed=7, ode_steps=4)
        # Four left-endpoint evaluations of t add (0 + .25 + .5 + .75) / 4.
        drift = torch.tensor([1.0, 3.0, 5.0])[:, None, None, None] + 0.375
        torch.testing.assert_close(paths, noise + drift)
        for draws, steps in [(0, 1), (1, 0)]:
            with self.assertRaises(ValueError):
                generate(flow, past, drug, draws, 7, steps)

    def test_draw_probabilities_averaged_after_softmax(self):
        paths = torch.zeros(2, 129, 1, L)
        paths[:, 0, 0, 0] = 10
        past, drug = torch.zeros(2, 2, L), torch.zeros(2, D)
        past[1, 0, 1] = 2
        drug[1, 2] = 1
        levels, changes = probabilities(ToyHead(), paths, past, drug)
        logits = paths[:, :, 0, :5] + past[:, None, 0, :5]
        assert_allclose(levels, logits.softmax(-1).mean(1), atol=1e-7)
        assert_allclose(changes, drug[:, :3].softmax(-1), atol=1e-7)

    def test_lower_median_direction_mode_and_nonfinite_rejection(self):
        p = np.array([[0.5, 0, 0, 0, 0.5], [0.4, 0.2, 0.2, 0.2, 0], [0, 0, 0, 0, 1]])
        d = np.eye(3)[[2, 0, 1]]
        levels, changes = decisions(p, d)
        assert_array_equal(levels, [1, 2, 5])
        assert_array_equal(changes, [2, 0, 1])
        for invalid in [(np.full_like(p, np.nan), d), (p, np.full_like(d, np.inf))]:
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                decisions(*invalid)
