import unittest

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

    def test_unassisted_replay_after_legacy_resume(self):
        replay = Replay(50)
        state = np.ones((4, 84, 84), np.uint8)
        policy = Endgame(dict(scoreless=90, assisting=True, pending=[2], stage2=True))
        self.assertEqual(policy.snapshot(), dict(scoreless=90, stage2=True))
        for reward in (0, 0, 1):
            policy.record(replay, state, 3, reward, state, False)
        self.assertEqual(policy.scoreless, 0)
        self.assertEqual(replay.count, 3)
        self.assertTrue(replay.valid[:3].all())

    def test_resume_discard_stalled(self):
        replay = Replay(50)
        state = np.ones((4, 84, 84), np.uint8)
        replay.add(state, 0, 0, state, False)
        policy = Endgame(dict(scoreless=1083105, stage2=True, pending=[2]))
        policy.discard_stalled(replay, state)
        self.assertEqual(policy.scoreless, 0)
        self.assertFalse(policy.stage2)
        self.assertFalse(replay.valid[1])
        self.assertEqual(replay.first, 2)
        replay.add(state * 3, 0, 0, state, False)
        stack = replay._stack(np.array([2]))[0]
        self.assertFalse(stack[:-1].any())
        np.testing.assert_array_equal(stack[-1], state[-1] * 3)
