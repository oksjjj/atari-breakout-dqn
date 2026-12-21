import unittest
from argparse import Namespace
from unittest.mock import MagicMock, call, patch

import numpy as np

from dqn import Replay
from train import train


class TestTraining(unittest.TestCase):
    def test_life_loss_preserves_game_and_only_game_end_is_terminal(self):
        def frame(value):
            return np.full((4, 84, 84), value, dtype=np.uint8)

        env = MagicMock()
        env.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
        env.action_space.sample.return_value = 2
        env.action_space.n = 4
        env.reset.side_effect = [(frame(10), {"lives": 5}), (frame(20), {"lives": 5})]
        env.step.side_effect = [
            (frame(11), 3, False, False, {"lives": 5}),
            (frame(12), 0, False, False, {"lives": 4}),
            (frame(13), 2, True, False, {"lives": 0}),
            (frame(21), 0, False, False, {"lives": 5}),
        ]
        replay = Replay(40)
        writer = MagicMock()
        args = Namespace(device="cpu", seed=42, steps=4, capacity=40,
                         warmup=32, weights=None, save_interval=100)
        with patch("train.device_for", return_value="cpu"), \
                patch("train.environment", return_value=env), patch("train.network"), \
                patch("train.torch.manual_seed"), patch("train.torch.optim.Adam"), \
                patch("train.Replay", return_value=replay), \
                patch("train.SummaryWriter") as summary, patch("train.save_weights"):
            summary.return_value.__enter__.return_value = writer
            train(args)
        self.assertEqual(env.reset.call_args_list, [call(seed=42), call()])
        self.assertEqual(env.step.call_args_list, [call(1), call(2), call(1), call(1)])
        self.assertEqual(replay.terminal[:4].tolist(), [0, 0, 1, 0])
        self.assertEqual(replay.start[:4].tolist(), [0, 0, 0, 3])
        self.assertEqual(replay.rewards[:4].tolist(), [1, 0, 1, 0])
        self.assertEqual(int(replay.frames[2, 0, 0]), 12)
        self.assertEqual(int(replay.frames[3, 0, 0]), 20)
        self.assertEqual([c for c in writer.add_scalar.call_args_list if c.args[0] == "episode/score"],
                         [call("episode/score", 5, 3)])
