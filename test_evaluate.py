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
            scores = evaluate(None, "cpu", episodes=1, seed=1000,
                              render=render, **options)
        environment.assert_called_once_with(render)
        env.reset.assert_called_once_with(seed=1000)
        return scores, env.step.call_args_list

    def test_render_defaults_to_full_game(self):
        scores, actions = self.run_episode(render=True)
        self.assertEqual(scores, [7])
        self.assertEqual(actions, [call(1), call(2), call(1)])

    def test_headless_defaults_to_full_game(self):
        scores, actions = self.run_episode(render=False)
        self.assertEqual(scores, [7])
        self.assertEqual(actions, [call(1), call(2), call(1)])

    def test_full_game_override_with_render(self):
        scores, actions = self.run_episode(render=True, single_life=False)
        self.assertEqual(scores, [7])
        self.assertEqual(actions, [call(1), call(2), call(1)])

    def test_single_life_override_with_render(self):
        scores, actions = self.run_episode(render=True, single_life=True)
        self.assertEqual(scores, [3])
        self.assertEqual(actions, [call(1), call(2)])

    def test_single_life_override_without_render(self):
        scores, actions = self.run_episode(render=False, single_life=True)
        self.assertEqual(scores, [3])
        self.assertEqual(actions, [call(1), call(2)])

    def test_single_life_batch_records_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoints"
            root.mkdir()
            weights = root / "step_00000100.pt"
            weights.touch()
            with patch("evaluate.evaluate", return_value=[3]) as mocked, \
                    patch("evaluate.SummaryWriter"):
                output = evaluate_checkpoints(root, "cpu", episodes=1, seed=1000,
                                              render=True, single_life=True)

            mocked.assert_called_once_with(weights, "cpu", 1, 1000, True, True)
            self.assertEqual(output.parent.name, "single_life")
            with (output / "checkpoint_scores.csv").open(newline="", encoding="utf-8") as f:
                row, = list(csv.DictReader(f))
            self.assertEqual(row["evaluation_mode"], "single_life")
            self.assertEqual(float(row["mean_score"]), 3)

    def test_render_batch_defaults_to_full_game(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoints"
            root.mkdir()
            weights = root / "step_00000100.pt"
            weights.touch()
            with patch("evaluate.evaluate", return_value=[7]) as mocked, \
                    patch("evaluate.SummaryWriter"):
                output = evaluate_checkpoints(root, "cpu", episodes=1, seed=1000, render=True)

            mocked.assert_called_once_with(weights, "cpu", 1, 1000, True, False)
            self.assertEqual(output.parent.name, "full_game")
            with (output / "checkpoint_scores.csv").open(newline="", encoding="utf-8") as f:
                row, = list(csv.DictReader(f))
            self.assertEqual(row["evaluation_mode"], "full_game")
            self.assertEqual(float(row["mean_score"]), 7)
