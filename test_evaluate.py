import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from evaluate import evaluate, evaluate_checkpoints


class TestEvaluate(unittest.TestCase):
    def run_episode(self, render, **options):
        # 첫 번째 생명 손실 이후에도 게임은 끝나지 않고 다음 공을 발사할 수 있다.
        env = MagicMock()
        env.__enter__.return_value = env
        env.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
        env.action_space.sample.return_value = 2
        env.reset.return_value = ("state", {"lives": 5})
        env.step.side_effect = [
            ("state", 1, False, False, {"lives": 5}),
            ("state", 2, False, False, {"lives": 4}),
            ("state", 4, True, False, {"lives": 0}),
        ]
        with patch("evaluate.environment", return_value=env) as environment:
            metrics = evaluate(None, "cpu", episodes=1, seed=1000,
                              render=render, **options)
        environment.assert_called_once_with(render)
        env.reset.assert_called_once_with(seed=1000)
        return metrics, env.step.call_args_list

    def test_render_defaults_to_single_life(self):
        metrics, actions = self.run_episode(render=True)
        self.assertEqual(metrics["mean_score"], 3)
        self.assertEqual(metrics["mean_moves"], 1)
        self.assertEqual(metrics["mean_length"], 2)
        self.assertEqual(metrics["mean_move_ratio"], 0.5)
        self.assertEqual(actions, [call(1), call(2)])

    def test_headless_defaults_to_single_life(self):
        metrics, actions = self.run_episode(render=False)
        self.assertEqual(metrics["mean_score"], 3)
        self.assertEqual(metrics["mean_moves"], 1)
        self.assertEqual(metrics["mean_length"], 2)
        self.assertEqual(metrics["mean_move_ratio"], 0.5)
        self.assertEqual(actions, [call(1), call(2)])

    def test_full_game_override_with_render(self):
        metrics, actions = self.run_episode(render=True, single_life=False)
        self.assertEqual(metrics["mean_score"], 7)
        self.assertEqual(metrics["mean_moves"], 1)
        self.assertEqual(metrics["mean_length"], 3)
        self.assertAlmostEqual(metrics["mean_move_ratio"], 1 / 3)
        self.assertEqual(actions, [call(1), call(2), call(1)])

    def test_single_life_override_with_render(self):
        metrics, actions = self.run_episode(render=True, single_life=True)
        self.assertEqual(metrics["mean_score"], 3)
        self.assertEqual(metrics["mean_moves"], 1)
        self.assertEqual(metrics["mean_length"], 2)
        self.assertEqual(metrics["mean_move_ratio"], 0.5)
        self.assertEqual(actions, [call(1), call(2)])

    def test_full_game_override_without_render(self):
        metrics, actions = self.run_episode(render=False, single_life=False)
        self.assertEqual(metrics["mean_score"], 7)
        self.assertEqual(metrics["mean_moves"], 1)
        self.assertEqual(metrics["mean_length"], 3)
        self.assertAlmostEqual(metrics["mean_move_ratio"], 1 / 3)
        self.assertEqual(actions, [call(1), call(2), call(1)])

    def test_render_batch_defaults_to_single_life(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoints"
            root.mkdir()
            weights = root / "step_00000100.pt"
            weights.touch()
            with patch("evaluate.evaluate", return_value={"mean_score": 3.0, "std_score": 0.0,
                                                 "min_score": 3.0, "max_score": 3.0,
                                                 "mean_moves": 1.0, "mean_length": 2.0,
                                                 "mean_move_ratio": 0.5}) as mocked, \
                    patch("evaluate.SummaryWriter") as summary:
                output = evaluate_checkpoints(root, "cpu", episodes=1, seed=1000, render=True)

            mocked.assert_called_once_with(weights, "cpu", 1, 1000, True, True)
            self.assertEqual(output.parent.name, "single_life")
            with (output / "checkpoint_scores.csv").open(newline="", encoding="utf-8") as f:
                row, = list(csv.DictReader(f))
            self.assertEqual(row["evaluation_mode"], "single_life")
            self.assertEqual(float(row["mean_score"]), 3)
            self.assertEqual(float(row["mean_moves"]), 1)
            self.assertEqual(float(row["mean_move_ratio"]), 0.5)
            writer = summary.return_value.__enter__.return_value
            writer.add_scalar.assert_any_call("eval/mean_moves", 1.0, 100)
            writer.add_scalar.assert_any_call("eval/mean_move_ratio", 0.5, 100)

    def test_full_game_batch_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoints"
            root.mkdir()
            weights = root / "step_00000100.pt"
            weights.touch()
            with patch("evaluate.evaluate", return_value={"mean_score": 7.0, "std_score": 0.0,
                                                 "min_score": 7.0, "max_score": 7.0,
                                                 "mean_moves": 1.0, "mean_length": 3.0,
                                                 "mean_move_ratio": 1 / 3}) as mocked, \
                    patch("evaluate.SummaryWriter"):
                output = evaluate_checkpoints(root, "cpu", episodes=1, seed=1000,
                                              render=True, single_life=False)

            mocked.assert_called_once_with(weights, "cpu", 1, 1000, True, False)
            self.assertEqual(output.parent.name, "full_game")
            with (output / "checkpoint_scores.csv").open(newline="", encoding="utf-8") as f:
                row, = list(csv.DictReader(f))
            self.assertEqual(row["evaluation_mode"], "full_game")
            self.assertEqual(float(row["mean_score"]), 7)
            self.assertEqual(float(row["mean_moves"]), 1)
            self.assertAlmostEqual(float(row["mean_move_ratio"]), 1 / 3)


    def test_multi_episode_score_and_movement_statistics(self):
        env = MagicMock()
        env.__enter__.return_value = env
        env.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
        env.action_space.sample.side_effect = [2, 0, 0]
        env.reset.return_value = ("state", {"lives": 5})
        env.step.side_effect = [
            ("state", 1, False, False, {"lives": 5}),
            ("state", 2, False, False, {"lives": 4}),
            ("state", 1, False, False, {"lives": 5}),
            ("state", 2, False, False, {"lives": 5}),
            ("state", 4, False, False, {"lives": 4}),
        ]
        with patch("evaluate.environment", return_value=env):
            metrics = evaluate(None, "cpu", episodes=2, seed=1000)
        self.assertEqual(metrics, {"mean_score": 5.0, "std_score": 2.0,
                                   "min_score": 3.0, "max_score": 7.0,
                                   "mean_moves": 0.5, "mean_length": 2.5,
                                   "mean_move_ratio": 0.25})
        self.assertEqual(env.reset.call_args_list, [call(seed=1000), call(seed=1001)])
