import unittest
from argparse import Namespace
from unittest.mock import MagicMock, call, patch

import numpy as np

from dqn import Replay
from train import parse_args, train


class TestTraining(unittest.TestCase):
    def test_defaults_follow_public_training_script_except_adam(self):
        with patch("sys.argv", ["train.py"]):
            args = parse_args()
        self.assertEqual((args.steps, args.capacity, args.warmup, args.seed),
                         (50_000_000, 1_000_000, 50_000, 1))
        self.assertEqual((args.save_interval, args.eval_interval, args.eval_steps, args.lr),
                         (125_000, 250_000, 125_000, 0.0001))

    def test_life_loss_is_terminal_without_resetting_actual_game(self):
        def frame(value):
            return np.full((4, 84, 84), value, dtype=np.uint8)

        env = MagicMock()
        env.__enter__.return_value = env
        env.action_space.n = 4
        env.reset.side_effect = [(frame(10), {"lives": 5}), (frame(20), {"lives": 5})]
        env.resume.return_value = (frame(13), {"lives": 4})
        env.step.side_effect = [
            (frame(11), 3, False, False, {"lives": 5}),
            (frame(12), 0, False, False, {"lives": 4}),
            (frame(14), 2, True, False, {"lives": 0}),
            (frame(21), 0, False, False, {"lives": 5}),
            (frame(22), 0, False, False, {"lives": 5}),
        ]
        replay = Replay(40)
        writer = MagicMock()
        args = Namespace(device="cpu", seed=1, steps=7, capacity=40,
                         warmup=32, weights=None, save_interval=100, lr=0.0001,
                         eval_interval=0, eval_steps=125000)
        with patch("train.device_for", return_value="cpu"), \
                patch("train.environment", return_value=env), patch("train.network"), \
                patch("train.torch.manual_seed"), patch("train.torch.optim.Adam") as adam, \
                patch("train.select_action", return_value=2), \
                patch("train.Replay", return_value=replay), \
                patch("train.SummaryWriter") as summary, patch("train.save_weights"):
            summary.return_value.__enter__.return_value = writer
            train(args)
            adam.assert_called_once()
        self.assertEqual(env.reset.call_args_list, [call(seed=1, random_start=False), call()])
        env.resume.assert_called_once_with()
        self.assertEqual(env.step.call_args_list, [call(2)] * 5)
        self.assertEqual(replay.valid[:7].tolist(), [1, 1, 0, 1, 0, 1, 1])
        self.assertEqual(replay.terminal[:7].tolist(), [0, 1, 0, 1, 0, 0, 0])
        self.assertEqual(replay.start[:7].tolist(), [0, 0, 0, 3, 3, 5, 5])
        self.assertEqual(replay.rewards[:7].tolist(), [1, 0, 0, 1, 0, 0, 0])
        self.assertEqual(int(replay.frames[3, 0, 0]), 13)
        self.assertEqual(int(replay.frames[5, 0, 0]), 20)
        self.assertEqual([c for c in writer.add_scalar.call_args_list if c.args[0] == "episode/score"],
                         [call("episode/score", 5, 4)])

    def test_periodic_validation_uses_separate_policy_and_saves_best(self):
        from config import EVAL_SEED

        frame = np.zeros((4, 84, 84), dtype=np.uint8)
        env = MagicMock()
        env.__enter__.return_value = env
        env.action_space.n = 4
        env.reset.return_value = (frame, {"lives": 5})
        env.step.return_value = (frame, 0, False, False, {"lives": 5})
        writer = MagicMock()
        args = Namespace(device="cpu", seed=1, steps=34, capacity=40,
                         warmup=32, weights=None, save_interval=100, lr=0.0001,
                         eval_interval=33, eval_steps=2)
        with patch("train.device_for", return_value="cpu"), \
                patch("train.environment", return_value=env), patch("train.network") as network, \
                patch("train.torch.manual_seed"), patch("train.torch.optim.Adam"), \
                patch("train.select_action", return_value=2), patch("train.Replay"), \
                patch("train.SummaryWriter") as summary, patch("train.save_weights"), \
                patch("train.play", return_value=[3, 7]) as play, patch("train.save_best") as best:
            summary.return_value.__enter__.return_value = writer
            train(args)
        play.assert_called_once_with(network.return_value, "cpu", EVAL_SEED, step_budget=2, max_frames=None)
        best.assert_called_once()
        self.assertIn(call("validation/mean_score", 5.0, 33), writer.add_scalar.call_args_list)
        self.assertEqual(env.step.call_count, 34)
        env.reset.assert_called_once_with(seed=1, random_start=False)
