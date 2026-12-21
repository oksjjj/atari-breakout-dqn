import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from evaluate import evaluate_checkpoints, list_checkpoints
from train import save_weights


class TestCheckpoints(unittest.TestCase):
    def test_save_weights_preserves_previous_steps_and_updates_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            model = torch.nn.Linear(2, 1)
            with torch.no_grad():
                model.weight.fill_(1.0)
            first = save_weights(model, run, 100)
            with torch.no_grad():
                model.weight.fill_(2.0)
            second = save_weights(model, run, 200)

            self.assertEqual(first.name, "step_00000100.pt")
            self.assertEqual(second.name, "step_00000200.pt")
            old = torch.load(first, map_location="cpu", weights_only=True)
            new = torch.load(second, map_location="cpu", weights_only=True)
            latest = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
            self.assertTrue(torch.all(old["weight"] == 1))
            self.assertTrue(torch.all(new["weight"] == 2))
            self.assertTrue(all(torch.equal(new[k], latest[k]) for k in new))
            self.assertFalse(list(run.rglob("*.tmp")))

    def test_list_checkpoints_sorts_by_numeric_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["step_100.pt", "step_2.pt", "step_10.pt", "latest.pt",
                         "step_20.tmp", "step_bad.pt"]:
                (root / name).touch()
            self.assertEqual([step for step, _ in list_checkpoints(root)], [2, 10, 100])

    def test_list_checkpoints_rejects_missing_and_duplicate_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                list_checkpoints(root)
            (root / "step_2.pt").touch()
            (root / "step_02.pt").touch()
            with self.assertRaises(ValueError):
                list_checkpoints(root)

    def test_batch_evaluation_uses_same_seed_and_logs_step_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoints"
            root.mkdir()
            for name in ["step_10.pt", "step_2.pt"]:
                (root / name).touch()

            device = torch.device("cpu")
            metrics = [{"mean_score": 3.0, "std_score": 1.0, "min_score": 2.0, "max_score": 4.0,
                        "mean_moves": 3.0, "mean_length": 6.0, "mean_move_ratio": 0.5},
                       {"mean_score": 12.0, "std_score": 2.0, "min_score": 10.0, "max_score": 14.0,
                        "mean_moves": 2.0, "mean_length": 8.0, "mean_move_ratio": 0.25}]
            with patch("evaluate.evaluate", side_effect=metrics) as mocked:
                output = evaluate_checkpoints(root, device, episodes=2, seed=1000)

            self.assertEqual([call.args for call in mocked.call_args_list], [
                (root / "step_2.pt", device, 2, 1000, False, True),
                (root / "step_10.pt", device, 2, 1000, False, True),
            ])
            self.assertEqual(output.parent.name, "single_life")
            with (output / "checkpoint_scores.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["step"]) for r in rows], [2, 10])
            self.assertEqual([float(r["mean_score"]) for r in rows], [3.0, 12.0])
            self.assertEqual([float(r["std_score"]) for r in rows], [1.0, 2.0])
            self.assertEqual([float(r["mean_moves"]) for r in rows], [3.0, 2.0])
            self.assertEqual([float(r["mean_move_ratio"]) for r in rows], [0.5, 0.25])
            self.assertTrue(all(r["seed"] == "1000" and r["episodes"] == "2" for r in rows))
            self.assertTrue(all(r["evaluation_mode"] == "single_life" for r in rows))
            events = EventAccumulator(str(output)).Reload()
            self.assertEqual([(x.step, x.value) for x in events.Scalars("eval/mean_score")],
                             [(2, 3.0), (10, 12.0)])
            self.assertEqual([(x.step, x.value) for x in events.Scalars("eval/mean_move_ratio")],
                             [(2, 0.5), (10, 0.25)])
