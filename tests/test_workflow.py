"""Exercise training, serialization and competition-format inference on the CPU."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd
import torch

from dose.data import DIRECTIONS
from dose.workflow import predict, train
from tests.test_data import make_fixture


class WorkflowTests(unittest.TestCase):
    def test_fit_reload_and_export(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            training, peeg, test = make_fixture(root)
            run, out = root / "fit", root / "final"
            scores = train(
                training,
                peeg,
                run,
                fm_steps=2,
                epochs=1,
                train_draws=2,
                val_draws=2,
                ode_steps=2,
                test_draws=2,
                batch=4,
            )
            self.assertEqual(scores, json.loads((run / "validation.json").read_text()))
            self.assertEqual(scores["episodes"], 6)
            self.assertEqual(scores["recordings"], 3)
            self.assertEqual(sum(map(sum, scores["level_confusion"])), 6)
            self.assertEqual(scores["best_epochs"], [1, 1, 1])
            self.assertTrue(0 <= scores["level_mae"] <= 4)
            checkpoint = run / "model.pt"
            self.assertEqual(predict(checkpoint, test, out), 2)
            with zipfile.ZipFile(out / "submission.zip") as z:
                self.assertEqual(z.namelist(), ["submission.csv"])
                self.assertEqual(
                    z.read("submission.csv"), (out / "submission.csv").read_bytes()
                )
            frame = pd.read_csv(out / "submission.csv", dtype={"episode_id": str})
            self.assertEqual(
                frame.columns.tolist(),
                ["episode_id", "predicted_moaas", "predicted_direction_of_change"],
            )
            self.assertEqual(frame.episode_id.tolist(), ["002", "001"])
            self.assertTrue(frame.predicted_moaas.between(1, 5).all())
            self.assertTrue(frame.predicted_direction_of_change.isin(DIRECTIONS).all())
            with self.assertRaises(FileExistsError):
                predict(checkpoint, test, out)
