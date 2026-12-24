import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np
import torch

from config import ADAM_LR, DISCOUNT, EPSILON_DECAY_STEPS, HISTORY_LENGTH, WARMUP
from dqn import (DQNEnvironment, Replay, life_penalty, device_for, environment, epsilon_at,
                 network, td_values, update)


class TestDQN(unittest.TestCase):
    def test_life_penalty(self):
        self.assertEqual(life_penalty(5, 5), 0)
        self.assertEqual(life_penalty(1, 0), -50)
        self.assertEqual(life_penalty(5, 3), -100)
        replay = Replay(10)
        frame = np.zeros((HISTORY_LENGTH, 84, 84), np.uint8)
        replay.add(frame, 0, 7, frame, True, penalty=life_penalty(5, 4))
        self.assertEqual(replay.rewards[0], -43)

    @patch("evaluate.environment")
    def test_auto_fire_and_score(self, environment):
        from evaluate import play
        env = environment.return_value.__enter__.return_value
        env.env.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE"]
        env.reset.return_value = (None, {"lives": 5})
        env.step.side_effect = [(None, 432, False, False, {"lives": 4}),
                                (None, 432, False, False, {"lives": 4})]
        raw = []
        scores = play(None, "cpu", 1, episodes=1, raw_scores=raw, verbose=False)
        self.assertEqual(env.step.call_args_list, [call(1), call(1)])
        self.assertEqual(raw, [864])
        self.assertEqual(scores, [814])

    def test_device(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"),
                                    (False, False, "cpu")]:
            with patch("torch.cuda.is_available", return_value=cuda), \
                    patch("torch.backends.mps.is_available", return_value=mps):
                self.assertEqual(device_for("auto").type, expected)
                if not cuda:
                    with self.assertRaises(RuntimeError):
                        device_for("cuda")

    def test_epsilon_schedule(self):
        self.assertAlmostEqual(epsilon_at(0, WARMUP), 1)
        self.assertAlmostEqual(epsilon_at(WARMUP, WARMUP), 1)
        self.assertAlmostEqual(epsilon_at(WARMUP + EPSILON_DECAY_STEPS // 2, WARMUP), 0.55)
        self.assertAlmostEqual(epsilon_at(WARMUP + EPSILON_DECAY_STEPS, WARMUP), 0.1)

    def test_replay_zero_pads_and_preserves_rewards_without_crossing_lives(self):
        def frame(value):
            return np.full((HISTORY_LENGTH, 84, 84), value, np.uint8)
        replay = Replay(20)
        replay.add(frame(10), 0, 14, frame(11), False)
        replay.add(frame(11), 1, 0, frame(12), True)
        replay.add(frame(20), 2, -4, frame(21), False)
        replay.add(frame(21), 3, 1, frame(22), False)
        self.assertEqual(replay._stack(np.array([1, 2, 3, 4]))[:, :, 0, 0].tolist(),
                         [[0] * (HISTORY_LENGTH - len(row)) + row
                          for row in ([10, 11], [10, 11, 12], [20], [20, 21])])
        self.assertEqual(replay.rewards[:5].tolist(), [14, 0, 0, -4, 1])
        self.assertEqual(replay.valid[:5].tolist(), [True, True, False, True, True])
        self.assertEqual(replay.terminal[:5].tolist(), [False, True, False, False, False])

    def test_replay_wraparound_samples_valid_history_and_next_state(self):
        replay = Replay(10, np.random.default_rng(1))
        for i in range(20):
            frame = np.full((HISTORY_LENGTH, 84, 84), i, np.uint8)
            replay.add(frame, 0, 4, frame + 1, False)
        indices = replay._draw(100)
        self.assertTrue(np.all(indices >= replay.count - replay.size + HISTORY_LENGTH))
        self.assertTrue(np.all(indices < replay.count - 1))
        np.testing.assert_array_equal(replay._stack(indices)[:, :, 0, 0],
                                      indices[:, None] - np.arange(HISTORY_LENGTH - 1, -1, -1))
        np.testing.assert_array_equal(replay._stack(indices + 1)[:, -1, 0, 0], indices + 1)

    def test_life_loss_interrupts_action_repeat_only_during_training(self):
        def rgb(value):
            return np.full((2, 2, 3), value, np.uint8)

        for training in (True, False):
            raw = MagicMock()
            raw.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
            raw.reset.return_value = (rgb(1), {"lives": 5})
            raw.step.side_effect = [
                (rgb(2), 0, False, False, {"lives": 5}),
                (rgb(3), 1, False, False, {"lives": 4}),
                (rgb(4), 2, False, False, {"lives": 4}),
                (rgb(5), 3, False, False, {"lives": 4}),
                (rgb(6), 4, False, False, {"lives": 4}),
            ]
            env = DQNEnvironment(raw, training=training)
            with patch("dqn.preprocess", side_effect=lambda x: np.full((84, 84), x[0, 0, 0], np.uint8)):
                state, _ = env.reset(seed=1, random_start=False)
                self.assertEqual(state[:, 0, 0].tolist(), [0] * (HISTORY_LENGTH - 1) + [2])
                state, reward, done, _, info = env.step(2)
                self.assertEqual(reward, 1 if training else 10)
                self.assertEqual(raw.step.call_args_list, [call(0)] + [call(2)] * (1 if training else 4))
                self.assertFalse(done)
                self.assertEqual(info["lives"], 4)
                self.assertEqual(state[-1, 0, 0], 3 if training else 6)

    def test_resume_only_uses_noop_and_zeroes_history(self):
        raw = MagicMock()
        raw.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
        frame = np.full((2, 2, 3), 8, np.uint8)
        raw.step.return_value = (frame, 0, False, False, {"lives": 4})
        env = DQNEnvironment(raw, training=True)
        with patch("dqn.MAX_NOOPS", 1), patch("dqn.preprocess", return_value=np.full((84, 84), 8, np.uint8)):
            state, info = env.resume()
        raw.reset.assert_not_called()
        self.assertEqual(raw.step.call_args_list, [call(0), call(0)])
        self.assertEqual(state[:, 0, 0].tolist(), [0] * (HISTORY_LENGTH - 1) + [8])
        self.assertEqual(info["lives"], 4)

    def test_td_target_drops_future_q_for_terminal(self):
        model = torch.nn.Linear(1, 2)
        target = torch.nn.Linear(1, 2)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
            target.weight.zero_()
            target.bias.copy_(torch.tensor([10., 20.]))
        x = torch.zeros(2, 1)
        batch = (x, x, torch.tensor([0, 1]), torch.tensor([-1., 1.]), torch.tensor([0., 1.]))
        _, y, _ = td_values(model, target, batch)
        np.testing.assert_allclose(y.cpu().numpy(), [-1 + DISCOUNT * 20, 1])

    def test_training(self):
        device = device_for("auto")
        with environment(training=True) as env:
            state, info = env.reset(seed=1)
            self.assertEqual(state.shape, (HISTORY_LENGTH, 84, 84))
            replay = Replay(100)
            for _ in range(40):
                nxt, reward, done, timeout, new_info = env.step(1)
                life_lost = new_info["lives"] < info["lives"]
                replay.add(state, 1, reward, nxt, life_lost or done, timeout)
                if done or timeout:
                    state, info = env.reset()
                elif life_lost:
                    state, info = env.resume()
                else:
                    state, info = nxt, new_info
            model = network(env.action_space.n).to(device)
            target = network(env.action_space.n).to(device)
            before = model[-1].bias.detach().clone()
            loss, _ = update(model, target, torch.optim.Adam(model.parameters(), lr=ADAM_LR),
                             replay.sample(32, device))
            self.assertTrue(torch.isfinite(loss).item())
            self.assertFalse(torch.equal(before, model[-1].bias))
