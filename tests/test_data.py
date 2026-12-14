"""Synthetic official-format examples, generated in temporary directories only."""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from dose.data import DIRECTIONS, DRUG_COLS, load_test, load_training

FEATURES = ["fast", "slow"]


def make_fixture(root, split="test_final"):
    """Return train, continuous pEEG and test directories for a tiny five-fold run."""
    root = Path(root)
    train, peeg, test = root / "train", root / "peeg", root / split
    for directory in (train, peeg, test):
        directory.mkdir(parents=True, exist_ok=True)

    episodes, labels, recordings, history = [], [], [], []
    origin = pd.Timestamp("2000-01-01")
    seconds = np.arange(195)
    for fold in range(5):
        rid = f"r{fold}"
        recordings.append((rid, fold))
        values = seconds + 200 * fold
        pd.DataFrame(
            {
                "time": origin + pd.to_timedelta(seconds, unit="s"),
                "slow": 1000 + values,
                "fast": values,
            }
        ).to_csv(peeg / f"{rid}_pEEG.csv", index=False)
        for j, offset in enumerate([60.25, 120]):
            eid = f"e{fold}{j}"
            anchor = origin + pd.Timedelta(seconds=offset)
            age = offset - 50.25
            episodes.append((eid, rid, anchor, 3 * j, 4, age))
            labels.append((eid, 1 + (fold + j) % 5, DIRECTIONS[(fold + j) % 3]))
            history.append((eid, -age, 4))

    base = [
        "index_dose_mg",
        "cumulative_prior_propofol_mg",
        "time_since_previous_propofol_s",
    ]
    history_cols = ["episode_id", "time_s", "dose_mg"]
    pd.DataFrame(
        episodes, columns=["episode_id", "recording_id", "index_time", *base]
    ).to_csv(train / "episodes.csv", index=False)
    pd.DataFrame(
        labels[::-1], columns=["episode_id", "target_moaas", "direction_of_change"]
    ).to_csv(train / "labels.csv", index=False)
    pd.DataFrame(recordings, columns=["recording_id", "cv_fold"]).to_csv(
        train / "recordings_info.csv", index=False
    )
    pd.DataFrame(history, columns=history_cols).to_csv(
        train / "propofol_history.csv", index=False
    )
    with h5py.File(train / "signals.h5", "w") as h:
        for eid, *_ in episodes:
            g = h.create_group(f"episodes/{eid}/peeg")
            g.attrs["columns"] = json.dumps(FEATURES)
            g.attrs["forward_support_s"] = json.dumps({"fast": 0, "slow": 1})

    pd.DataFrame(
        [("002", 2, 7, 30), ("001", 0, 0, None)], columns=["episode_id", *base]
    ).to_csv(test / f"episodes_{split}.csv", index=False)
    pd.DataFrame(
        [("002", -30, 4), ("002", -121, 1), ("002", -120, 2)], columns=history_cols
    ).to_csv(test / f"propofol_history_{split}.csv", index=False)
    with h5py.File(test / f"signals_{split}.h5", "w") as h:
        for eid in ["001", "002"]:
            g = h.create_group(f"episodes/{eid}/peeg")
            g.attrs["columns"] = json.dumps(FEATURES[::-1])
            g["time_s"] = [-30.2, -30, -29.2, -28.8, -0.1, 0]
            g["values"] = [
                [99, 99],
                [1, 2],
                [np.nan, 3],
                [4, 5],
                [6, int(eid)],
                [99, 99],
            ]
    return train, peeg, test


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.train, self.peeg, self.test = make_fixture(tmp.name)

    def test_training_alignment_labels_and_auxiliary_exposure(self):
        w = load_training(self.train, self.peeg)
        self.assertEqual(w.features, FEATURES)
        self.assertEqual(w.x.shape, (10, 30, 2))
        self.assertEqual(w.y.shape, w.x.shape)
        self.assertEqual(w.drug.shape, (10, 9))
        self.assertEqual(w.x.dtype, np.float32)
        np.testing.assert_array_equal(w.folds, np.repeat(np.arange(5), 2))
        np.testing.assert_array_equal(w.level[:4], [0, 1, 1, 2])
        np.testing.assert_array_equal(w.direction[:4], [0, 1, 1, 2])
        np.testing.assert_array_equal(w.x[0, [0, -1]], [[31, 1030], [60, 1059]])
        np.testing.assert_array_equal(w.y[0, [0, -1]], [[91, 1090], [120, 1119]])
        np.testing.assert_array_equal(w.x[1, -1], [119, 1118])
        np.testing.assert_array_equal(w.drug[0, :6], [0, 4, 10, 1, 4, 4])

        # Eight 15 s stride windows and one off-grid dose event per recording.
        self.assertEqual(w.extra_x.shape, (45, 30, 2))
        self.assertEqual(w.extra_y.shape, w.extra_x.shape)
        self.assertEqual(w.extra_drug.shape, (45, 9))
        np.testing.assert_array_equal(w.extra_ids, np.repeat(w.record_ids[::2], 9))
        np.testing.assert_allclose(w.extra_drug[2, :6], [0, 4, 9.75, 1, 4, 4])
        np.testing.assert_allclose(w.extra_drug[6, :6], [3, 4, 69.75, 1, 4, 4])
        self.assertTrue(np.isnan(w.extra_drug[7]).all())
        np.testing.assert_allclose(w.extra_drug[8, :6], [4, 0, np.nan, 0, 0, 0])
        self.assertEqual(w.extra_x[8, -1, 0], 50)

    def test_gap_does_not_shift_auxiliary_windows(self):
        path = self.peeg / "r0_pEEG.csv"
        pd.read_csv(path).drop(index=90).to_csv(path, index=False)
        w = load_training(self.train, self.peeg)
        # Two grid windows and the off-grid event lose part of their future.
        keep = w.extra_ids == "r0"
        np.testing.assert_array_equal(
            w.extra_x[keep, 0, 0], [0, 45, 60, 75, np.nan, 105]
        )
        np.testing.assert_array_equal(
            w.extra_y[keep, 0, 0], [60, 105, 120, 135, 150, 165]
        )
        self.assertTrue(np.isfinite(w.extra_y).all())

    def test_gaps_and_empty_auxiliary_pool(self):
        for path in self.peeg.glob("*_pEEG.csv"):
            short = pd.read_csv(path).iloc[:80].drop(index=42)
            short.to_csv(path, index=False)
        w = load_training(self.train, self.peeg)
        self.assertTrue(np.isnan(w.x[0, 11, 0]))
        self.assertEqual(w.x[0, 12, 0], 43)
        self.assertTrue(np.isnan(w.y).all())
        self.assertEqual(w.extra_x.shape, (0, 30, 2))
        self.assertEqual(w.extra_drug.shape, (0, 9))

    def test_test_split_order_missing_samples_and_nine_doses(self):
        for split in ["test_final", "test_feedback"]:
            with self.subTest(split=split):
                _, _, directory = make_fixture(self.test.parent, split)
                ids, x, drug = load_test(directory, FEATURES)
                self.assertEqual(ids.tolist(), ["002", "001"])
                self.assertEqual(x.shape, (2, 30, 2))
                self.assertEqual(x.dtype, np.float32)
                np.testing.assert_array_equal(
                    x[0, [0, 1, -1]], [[3, 1], [5, 4], [2, 6]]
                )
                self.assertTrue(np.isnan(x[0, 2:-1]).all())
                self.assertEqual(drug.dtype, np.float32)
                self.assertEqual(drug.shape, (2, len(DRUG_COLS)))
                decayed = [
                    2 ** (-121 / s) + 2 * 2 ** (-120 / s) + 4 * 2 ** (-30 / s)
                    for s in (30, 120, 600)
                ]
                np.testing.assert_allclose(drug[0], [2, 7, 30, 3, 4, 6, *decayed])
                np.testing.assert_allclose(drug[1], [0, 0, np.nan, 0, 0, 0, 0, 0, 0])

    def test_reject_ambiguous_fold_and_nonprior_history(self):
        with (self.train / "recordings_info.csv").open("a") as out:
            out.write("r0,3\n")
        with self.assertRaises(ValueError):
            load_training(self.train, self.peeg)
        with (self.test / "propofol_history_test_final.csv").open("a") as out:
            out.write("002,0,8\n")
        with self.assertRaisesRegex(ValueError, "strictly negative"):
            load_test(self.test, FEATURES)
