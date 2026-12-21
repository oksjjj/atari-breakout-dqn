import unittest
from argparse import Namespace
from unittest.mock import MagicMock, call, patch

import numpy as np

from dqn import Replay
from train import train


class TestLifeTraining(unittest.TestCase):
    def run_training(self, single_life, done=False, timeout=False, life_lost=True):
        def frame(value):
            return np.full((4, 84, 84), value, dtype=np.uint8)

        env = MagicMock()
        env.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
        env.action_space.sample.return_value = 2
        env.action_space.n = 4
        env.reset.side_effect = [(frame(10), {"lives": 5}), (frame(20), {"lives": 5})]
        ends = done or timeout or (single_life and life_lost)
        remaining = 4 if life_lost else 5
        env.step.side_effect = [
            (frame(11), 1, False, False, {"lives": 5}),
            (frame(12), 2, done, timeout, {"lives": remaining}),
            (frame(21), 4, False, False, {"lives": 5 if ends else remaining}),
        ]

        replay = Replay(40)
        writer = MagicMock()
        args = Namespace(device="cpu", seed=42, steps=3, capacity=40, warmup=32,
                         weights=None, save_interval=100, single_life=single_life)
        with patch("train.device_for", return_value="cpu"), \
                patch("train.environment", return_value=env), \
                patch("train.network"), patch("train.torch.manual_seed"), \
                patch("train.torch.optim.Adam"), patch("train.Replay", return_value=replay), \
                patch("train.SummaryWriter") as summary, patch("train.save_weights"):
            summary.return_value.__enter__.return_value = writer
            train(args)
        return env, replay, writer

    def test_single_life_loss_is_terminal_and_resets_game(self):
        env, replay, writer = self.run_training(single_life=True)
        self.assertEqual(env.reset.call_args_list, [call(seed=42), call()])
        self.assertEqual(env.step.call_args_list, [call(1), call(2), call(1)])
        self.assertEqual(replay.terminal[:3].tolist(), [0, 1, 0])
        self.assertEqual(replay.start[:3].tolist(), [0, 0, 2])
        self.assertEqual(int(replay.frames[2, 0, 0]), 20)
        self.assertIn(call("episode/score", 3, 2), writer.add_scalar.call_args_list)
        self.assertIn(call("episode/length", 2, 2), writer.add_scalar.call_args_list)

    def test_full_game_life_loss_keeps_episode_running(self):
        env, replay, writer = self.run_training(single_life=False)
        env.reset.assert_called_once_with(seed=42)
        self.assertEqual(env.step.call_args_list, [call(1), call(2), call(1)])
        self.assertEqual(replay.terminal[:3].tolist(), [0, 0, 0])
        self.assertEqual(replay.start[:3].tolist(), [0, 0, 0])
        self.assertEqual(int(replay.frames[2, 0, 0]), 12)
        self.assertFalse(any(c.args[0] == "episode/score" for c in writer.add_scalar.call_args_list))

    def test_timeout_resets_history_without_marking_terminal(self):
        env, replay, _ = self.run_training(single_life=True, timeout=True, life_lost=False)
        self.assertEqual(env.reset.call_count, 2)
        self.assertEqual(replay.terminal[:3].tolist(), [0, 0, 0])
        self.assertEqual(replay.start[:3].tolist(), [0, 0, 2])

    def test_actual_game_end_is_terminal_in_both_modes(self):
        for single_life in (True, False):
            with self.subTest(single_life=single_life):
                env, replay, _ = self.run_training(single_life=single_life, done=True,
                                                   life_lost=False)
                self.assertEqual(env.reset.call_count, 2)
                self.assertEqual(replay.terminal[:3].tolist(), [0, 1, 0])
                self.assertEqual(replay.start[:3].tolist(), [0, 0, 2])
