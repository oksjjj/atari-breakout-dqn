import unittest

import numpy as np
import torch

from atari import environment
from DQN_Large.mcts import capture, restore, choose


class RenderSearchTest(unittest.TestCase):
    def test_search_isolated_and_branch_matches_live_game(self):
        with environment() as live, environment(training=True) as sim:
            live.reset(seed=17)
            sim.reset(seed=4)
            live.episode_score = 123
            original = capture(live)
            model = lambda x: torch.zeros((1, live.action_space.n))
            action = choose(live, sim, model, "cpu", np.random.default_rng(8))
            self.assertEqual(original[0].serialize(), capture(live)[0].serialize())
            self.assertEqual(live.episode_score, 123)
            restore(sim, original)
            expected = live.step(action)
            actual = sim.step(action)
            np.testing.assert_array_equal(expected[0], actual[0])
            self.assertEqual(expected[1:], actual[1:])
            self.assertEqual(live.episode_score, sim.episode_score)

    def test_stall_exploration(self):
        from unittest.mock import Mock
        from playback import planned_action

        search, env, frames, rng = Mock(return_value=2), Mock(), Mock(), Mock()
        rng.random.side_effect = [0.09, 0.10]
        rng.integers.return_value = 3
        env.action_space.n = 4
        for steps, expected in [(224, 2), (225, 3), (226, 2), (0, 2)]:
            self.assertEqual(planned_action(search, env, None, frames, steps, rng), expected)
        frames.flush.assert_called_once()
        rng.integers.assert_called_once_with(4)
