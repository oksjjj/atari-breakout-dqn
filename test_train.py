import unittest
from argparse import Namespace
from unittest.mock import MagicMock, call, patch

import numpy as np

from dqn import Replay, movement_actions
from train import (
    DEFAULT_MOVEMENT_PENALTY,
    DEFAULT_MOVEMENT_PENALTY_RAMP_STEPS,
    DEFAULT_MOVEMENT_PENALTY_START,
    learning_reward,
    movement_penalty_at,
    train,
)


class TestLifeTraining(unittest.TestCase):
    def run_training(self, single_life, done=False, timeout=False, life_lost=True,
                     movement_penalty=DEFAULT_MOVEMENT_PENALTY,
                     movement_penalty_start=0, movement_penalty_ramp_steps=0):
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
                         weights=None, save_interval=100, single_life=single_life,
                         movement_penalty=movement_penalty,
                         movement_penalty_start=movement_penalty_start,
                         movement_penalty_ramp_steps=movement_penalty_ramp_steps)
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


    def test_reward_clipping_precedes_movement_penalty(self):
        penalty = DEFAULT_MOVEMENT_PENALTY
        self.assertEqual(learning_reward(7, False, penalty), 1.0)
        self.assertAlmostEqual(learning_reward(7, True, penalty), 1.0 - penalty)
        self.assertAlmostEqual(learning_reward(0, True, penalty), -penalty)
        self.assertEqual(learning_reward(0, False, penalty), 0.0)
        self.assertEqual(learning_reward(7, True, 0.0), 1.0)
        self.assertEqual(learning_reward(-2, False, penalty), -1.0)
        self.assertEqual(movement_actions(["NOOP", "FIRE", "LEFT", "RIGHT"]), {2, 3})

    def test_movement_penalty_is_preserved_in_replay_and_not_game_score(self):
        _, replay, writer = self.run_training(single_life=True)
        np.testing.assert_allclose(replay.rewards[:3], [1.0, 1.0 - DEFAULT_MOVEMENT_PENALTY, 1.0])
        self.assertIn(call("episode/score", 3, 2), writer.add_scalar.call_args_list)
        self.assertIn(call("episode/moves", 1, 2), writer.add_scalar.call_args_list)
        self.assertIn(call("episode/move_ratio", 0.5, 2), writer.add_scalar.call_args_list)
        reward_log = next(c.args[1] for c in writer.add_scalar.call_args_list
                          if c.args[0] == "episode/learning_reward")
        self.assertAlmostEqual(reward_log, 2.0 - DEFAULT_MOVEMENT_PENALTY)

    def test_zero_penalty_preserves_original_clipped_rewards(self):
        _, replay, _ = self.run_training(single_life=True, movement_penalty=0.0)
        np.testing.assert_allclose(replay.rewards[:3], [1, 1, 1])

    def test_default_penalty_schedule_boundaries(self):
        start = DEFAULT_MOVEMENT_PENALTY_START
        ramp = DEFAULT_MOVEMENT_PENALTY_RAMP_STEPS
        maximum = DEFAULT_MOVEMENT_PENALTY
        for step, expected in [(1, 0.0), (start, 0.0),
                               (start + 1, maximum / ramp),
                               (start + ramp // 2, maximum / 2),
                               (start + ramp, maximum),
                               (start + ramp + 1, maximum)]:
            with self.subTest(step=step):
                self.assertAlmostEqual(movement_penalty_at(step, maximum, start, ramp), expected)

    def test_zero_ramp_applies_maximum_immediately_after_start(self):
        self.assertEqual(movement_penalty_at(1, 0.005, 0, 0), 0.005)
        self.assertEqual(movement_penalty_at(10, 0.005, 10, 0), 0.0)
        self.assertEqual(movement_penalty_at(11, 0.005, 10, 0), 0.005)
        self.assertEqual(movement_penalty_at(200, 0.0, 0, 100), 0.0)

    def test_initial_steps_store_unpenalized_rewards(self):
        _, replay, writer = self.run_training(single_life=True, movement_penalty_start=10)
        np.testing.assert_allclose(replay.rewards[:3], [1, 1, 1])
        self.assertIn(call("train/movement_penalty", 0.0, 3), writer.add_scalar.call_args_list)

    def test_ramp_uses_current_penalty_in_replay_and_logs(self):
        _, replay, writer = self.run_training(single_life=True, movement_penalty_start=1,
                                               movement_penalty_ramp_steps=2)
        np.testing.assert_allclose(replay.rewards[:3],
                                   [1, 1 - DEFAULT_MOVEMENT_PENALTY / 2, 1])
        self.assertIn(call("episode/score", 3, 2), writer.add_scalar.call_args_list)
        self.assertIn(call("train/movement_penalty", DEFAULT_MOVEMENT_PENALTY, 3),
                      writer.add_scalar.call_args_list)
