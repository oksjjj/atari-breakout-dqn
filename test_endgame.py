import unittest
from unittest.mock import MagicMock

import numpy as np

from atari import environment
from dqn import Replay
from endgame import Endgame, brick_count, second_wall


def board(count):
    rgb = np.zeros((210, 160, 3), np.uint8)
    for i in range(count):
        y = 57 + 6 * (i // 18)
        x = 8 + 8 * (i % 18)
        rgb[y:y+6, x:x+8, 0] = 200
    return rgb


class EndgameTest(unittest.TestCase):
    def test_wall(self):
        with environment() as env:
            env.reset(seed=17)
            self.assertEqual(brick_count(env.raw[-1]), 108)
        frame = board(10)
        frame[87:91, 8:10, 0] = 200
        self.assertEqual(brick_count(frame), 10)
        self.assertFalse(second_wall(432, board(0)))
        self.assertTrue(second_wall(432, board(108)))

    def test_thresholds_and_resume(self):
        env = MagicMock()
        env.episode_score = 420
        rng = np.random.default_rng(3)
        policy = Endgame(env, rng)
        replay = Replay(50)
        state = np.ones((4, 84, 84), np.uint8)
        env.raw = [board(11)]
        self.assertEqual(policy.policy(env, .01, replay, state), (.01, None))
        env.raw = [board(10)]
        for _ in range(90):
            self.assertEqual(policy.policy(env, .01, replay, state), (0, None))
            policy.record(replay, state, 2, 0, state, False)
        self.assertIs(policy.policy(env, .01, replay, state)[1], policy.escape)
        policy.record(replay, state, 2, 0, state, False)
        policy.escape.pending.extend([2, 0])
        policy = Endgame(env, rng, policy.snapshot())
        self.assertEqual(list(policy.policy(env, .01, replay, state)[1].pending), [2, 0])
        self.assertEqual(replay.count, 91)
        nxt = state * 5
        policy.record(replay, state, 2, 1, nxt, False)
        self.assertFalse(policy.escape.pending)
        self.assertEqual(policy.policy(env, .01, replay, nxt), (0, None))
        policy.record(replay, nxt, 3, 0, nxt, False)
        self.assertFalse(replay.valid[40:44].any())
        np.testing.assert_array_equal(replay._stack(np.array([94]))[0], nxt)
        env.episode_score = 432
        env.raw = [board(108)]
        self.assertEqual(policy.policy(env, .01, replay, nxt), (.01, None))
        env.episode_score = 860
        env.raw = [board(4)]
        self.assertEqual(policy.policy(env, .01, replay, nxt), (0, None))

    def test_escape_independent_of_score_and_bricks(self):
        for score, bricks in [(0, 108), (420, 11), (431, 108), (432, 0), (500, 80)]:
            with self.subTest(score=score, bricks=bricks):
                env = MagicMock(episode_score=score, raw=[board(bricks)])
                policy = Endgame(env, np.random.default_rng(1), dict(scoreless=89))
                replay = Replay(50)
                state = np.ones((4, 84, 84), np.uint8)
                self.assertEqual(policy.policy(env, .01, replay, state), (.01, None))
                policy.record(replay, state, 2, 0, state, False)
                self.assertIs(policy.policy(env, .01, replay, state)[1], policy.escape)
                policy.scoreless = 1800
                self.assertEqual(policy.policy(env, .01, replay, state), (.01, None))

    def test_stalled_checkpoint_resumes_sampling(self):
        env = MagicMock()
        env.episode_score = 431
        env.raw = [board(1)]
        policy = Endgame(env, np.random.default_rng(1),
                         dict(scoreless=350000, assisting=True, pending=[2, 3]))
        replay = Replay(50)
        state = np.ones((4, 84, 84), np.uint8)
        self.assertEqual(policy.policy(env, .01, replay, state), (.10, None))
        self.assertFalse(policy.escape.pending)
        self.assertEqual(replay.count, 3)
        policy.record(replay, state, 2, 1, state, False)
        self.assertTrue(replay.valid[3])
        self.assertEqual(policy.scoreless, 0)
        self.assertEqual(policy.policy(env, .01, replay, state), (0, None))

    def test_stall_schedule(self):
        from endgame import stall_epsilon
        self.assertEqual([stall_epsilon(n) for n in (1799, 1800, 2699, 2700, 3599, 3600)],
                         [0, .01, .01, .05, .05, .10])

    def test_resume_discard_stalled(self):
        replay = Replay(50)
        state = np.ones((4, 84, 84), np.uint8)
        replay.add(state, 0, 0, state, False)
        policy = Endgame(MagicMock(), np.random.default_rng(1),
                         dict(scoreless=1083105, stage2=True, pending=[2]))
        policy.discard_stalled(replay, state)
        self.assertEqual(policy.scoreless, 0)
        self.assertFalse(policy.stage2 or policy.escape.pending)
        self.assertFalse(replay.valid[1])
        self.assertEqual(replay.first, 2)
        replay.add(state * 3, 0, 0, state, False)
        stack = replay._stack(np.array([2]))[0]
        self.assertFalse(stack[:-1].any())
        np.testing.assert_array_equal(stack[-1], state[-1] * 3)
