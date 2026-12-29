import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np
import torch

from config import RMSPROP_LR, DISCOUNT, EPSILON_DECAY_STEPS, WARMUP
from dqn import Replay, CenteredRMSprop, epsilon_at, td_values, update
from atari import HISTORY_LENGTH, AtariEnvironment, device_for, environment, network


class TestDQN(unittest.TestCase):
    @patch("playback.environment")
    def test_policy_selects_action_and_raw_score(self, environment):
        from playback import play
        env = environment.return_value.__enter__.return_value
        env.env.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE"]
        env.reset.return_value = (None, {"lives": 5})
        env.step.side_effect = [(None, 432, False, False, {"lives": 4}),
                                (None, 432, True, False, {"lives": 4})]
        raw = []
        scores = play(None, "cpu", 1, episodes=1, raw_scores=raw, verbose=False, actor=lambda state: 2)
        self.assertEqual(env.step.call_args_list, [call(2), call(2)])
        self.assertEqual(raw, [864])
        self.assertEqual(scores, [864])

    @patch("playback.select_action", return_value=2)
    @patch("playback.environment")
    @patch("playback.PaddleEscape")
    def test_conditional_exploration(self, escape, environment, select):
        from playback import play
        env = environment.return_value.__enter__.return_value
        env.reset.return_value = (None, {"lives": 5})
        env.step.side_effect = [
            (None, int(i == 92), i == 184, False, {"lives": 5 if i < 183 else 4})
            for i in range(1, 185)
        ]
        play(object(), "cpu", 1, episodes=1, verbose=False)
        self.assertTrue(env.step.call_args.kwargs["match_training_serve"])
        self.assertEqual([c.args[3] for c in select.call_args_list],
                         [0.0] * 184)
        self.assertEqual([i for i, c in enumerate(env.step.call_args_list, 1)
                          if c.kwargs["frame_control"] is not None], [91, 92, 183])
        self.assertEqual(escape.call_count, 2)

    @patch("playback.select_action", return_value=2)
    @patch("playback.environment")
    @patch("playback.PaddleEscape")
    def test_minute_without_score(self, escape, environment, select):
        from playback import play
        env = environment.return_value.__enter__.return_value
        env.reset.return_value = (None, {"lives": 5})
        # 첫 구간은 득점, 두 번째 구간은 생명 손실로 초기화한다.
        env.step.side_effect = [
            (None, int(i == 902), i == 1805, False, {"lives": 5 if i < 1804 else 4})
            for i in range(1, 1806)
        ]
        play(object(), "cpu", 1, episodes=1, verbose=False)
        self.assertEqual([c.args[3] for c in select.call_args_list],
                         [0.0] * 1805)
        self.assertEqual([c.kwargs["frame_control"] is not None for c in env.step.call_args_list],
                         ([False] * 90 + [True] * 812) * 2 + [False])

    @patch("atari.MAX_NOOPS", 1)
    @patch("atari.preprocess", side_effect=lambda frame: frame[:, :, 0])
    def test_eval_serve_matches_training(self, preprocess):
        raw = MagicMock()
        raw.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT"]
        frame = lambda n: np.full((84, 84, 3), n, np.uint8)
        for timeout in (False, True):
            raw.reset_mock()
            env = AtariEnvironment(raw)
            env.info = {"lives": 5}
            env.history.extend([frame(9)[:, :, 0]] * 4)
            raw.step.side_effect = [(frame(9), 1, False, False, {"lives": 4}),
                                    (frame(2), 0, False, timeout, {"lives": 4}),
                                    (frame(3), 0, False, False, {"lives": 4}),
                                    (frame(4), 0, False, False, {"lives": 4})]
            obs, score, done, truncated, info = env.step(2, match_training_serve=True)
            self.assertEqual(raw.step.call_args_list, [call(2), call(0)] +
                             ([] if timeout else [call(0), call(1)]))
            self.assertEqual(obs[:, 0, 0].tolist(), [0, 0, 0, 2 if timeout else 4])
            self.assertEqual((score, done, truncated, info["lives"]), (1, False, timeout, 4))
            raw.reset.assert_not_called()

    @patch("playback.game_window")
    @patch("playback.select_action", return_value=0)
    @patch("playback.environment")
    def test_frame_limit_only_without_display(self, environment, select, window):
        from playback import play
        window.return_value.__enter__.return_value.return_value = 0
        env = environment.return_value.__enter__.return_value
        env.reset.return_value = (None, {"lives": 1})
        for render, human, actor in [(True, False, None), (True, False, lambda s: 0),
                                     (False, True, None), (False, False, None)]:
            with self.subTest(render=render, human=human, actor=actor):
                env.step.side_effect = [(None, 855, False, False, {"lives": 1}),
                                        (None, 9, True, False, {"lives": 1})]
                limit = 1 if human else 4
                scores = play(object(), "cpu", 1, episodes=1, render=render, human=human,
                              actor=actor, max_frames=limit, verbose=False)
                self.assertEqual(environment.call_args.kwargs["max_frames"],
                                 None if render or human else limit)
                self.assertEqual(scores, [864] if render or human else [855])

    @patch("atari.preprocess", return_value=np.zeros((84, 84), np.uint8))
    def test_clear_stops_on_winning_frame(self, preprocess):
        frame = np.zeros((2, 2, 3), np.uint8)
        for training, repeat in [(True, 4), (False, 4), (False, 1)]:
            raw = MagicMock()
            raw.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE"]
            raw.reset.return_value = frame, {"lives": 5}
            raw.step.return_value = frame, 0, False, False, {"lives": 5}
            env = AtariEnvironment(raw, training=training, action_repeat=repeat)
            env.reset(random_start=False)
            env.episode_score = 431
            raw.step.side_effect = [(frame, 1, False, False, {"lives": 5})] + [
                (frame, 0, False, False, {"lives": 5})] * (repeat - 1)
            self.assertFalse(env.step(0)[2])
            raw.step.side_effect = None
            env.resume()
            self.assertEqual(env.episode_score, 432)
            env.episode_score = 857
            raw.reset_mock()
            raw.step.return_value = frame, 7, False, False, {"lives": 1}
            _, reward, done, timeout, info = env.step(0)
            raw.step.assert_called_once_with(0)
            self.assertEqual((reward, done, timeout, info["lives"]), (7, True, False, 1))
            self.assertEqual(env.episode_score, 864)
            raw.step.return_value = frame, 0, False, False, {"lives": 5}
            env.reset(random_start=False)
            self.assertEqual(env.episode_score, 0)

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
        self.assertAlmostEqual(epsilon_at(WARMUP + EPSILON_DECAY_STEPS // 2, WARMUP), 0.50005)
        self.assertAlmostEqual(epsilon_at(WARMUP + EPSILON_DECAY_STEPS, WARMUP), 0.0001)
        self.assertEqual(epsilon_at(34_750_000, WARMUP), 0.0001)

    def test_replay_zero_pads_and_clips_rewards_without_crossing_lives(self):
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
        self.assertEqual(replay.rewards[:5].tolist(), [1, 0, 0, -1, 1])
        self.assertEqual(replay.valid[:5].tolist(), [True, True, False, True, True])
        self.assertEqual(replay.terminal[:5].tolist(), [False, True, False, False, False])

    def test_escape_splits_replay_without_false_terminal(self):
        replay = Replay(12, np.random.default_rng(1))

        def state(n):
            return np.stack([np.full((84, 84), i, np.uint8) for i in range(n-3, n+1)])

        for n in range(4, 14):
            replay.add(state(n), 2, 0, state(n+1), False)
        replay.begin_escape(state(14))
        replay.end_escape(state(50))
        replay.add(state(50), 3, 0, state(51), False)
        replay.add(state(51), 0, 0, state(52), False)
        np.testing.assert_array_equal(replay._stack(np.array([9, 10, 14, 15])),
                                      [state(13), state(14), state(50), state(51)])
        self.assertFalse(replay.terminal[9])
        self.assertFalse(set(replay._draw(256)) & {10, 11, 12, 13})

    def test_escape_life_loss_starts_zero_padded_history(self):
        replay = Replay(20)
        state = np.ones((4, 84, 84), np.uint8)
        replay.add(state, 0, 0, state, False)
        replay.begin_escape(state)
        # 개입 중 생명을 잃으면 이력을 이어 붙이지 않고 새 서브부터 저장한다.
        replay.add(state * 2, 3, 0, state, False)
        self.assertEqual(replay._stack(np.array([2]))[0, :, 0, 0].tolist(), [0, 0, 0, 2])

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

    def test_auto_fire_at_reset_and_after_life_loss(self):
        def rgb(value):
            return np.full((2, 2, 3), value, np.uint8)

        for training in (True, False):
            raw = MagicMock()
            raw.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
            raw.reset.return_value = (rgb(1), {"lives": 5})
            raw.step.side_effect = [
                (rgb(2), 0, False, False, {"lives": 5}),
                (rgb(2), 0, False, False, {"lives": 5}),
                (rgb(3), 1, False, False, {"lives": 4}),
                (rgb(4), 2, False, False, {"lives": 4}),
                (rgb(5), 3, False, False, {"lives": 4}),
                (rgb(6), 4, False, False, {"lives": 4}),
            ]
            env = AtariEnvironment(raw, training=training)
            with patch("atari.preprocess", side_effect=lambda x: np.full((84, 84), x[0, 0, 0], np.uint8)):
                state, _ = env.reset(seed=1, random_start=False)
                self.assertEqual(state[:, 0, 0].tolist(), [0] * (HISTORY_LENGTH - 1) + [2])
                state, reward, done, _, info = env.step(2)
                self.assertEqual(reward, 1 if training else 3)
                self.assertEqual(raw.step.call_args_list, [call(0), call(1), call(2)] + ([] if training else [call(1)]))
                self.assertFalse(done)
                self.assertEqual(info["lives"], 4)
                self.assertEqual(state[-1, 0, 0], 3 if training else 4)

    def test_resume_fires_after_noops_and_zeroes_history(self):
        raw = MagicMock()
        raw.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
        frame = np.full((2, 2, 3), 8, np.uint8)
        raw.step.return_value = (frame, 0, False, False, {"lives": 4})
        env = AtariEnvironment(raw, training=True)
        with patch("atari.MAX_NOOPS", 1), patch("atari.preprocess", return_value=np.full((84, 84), 8, np.uint8)):
            state, info = env.resume()
        raw.reset.assert_not_called()
        self.assertEqual(raw.step.call_args_list, [call(0), call(0), call(1)])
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
            loss, _ = update(model, target, CenteredRMSprop(model.parameters(), lr=RMSPROP_LR),
                             replay.sample(32, device))
            self.assertTrue(torch.isfinite(loss).item())
            self.assertFalse(torch.equal(before, model[-1].bias))
