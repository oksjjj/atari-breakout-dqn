import unittest
from unittest.mock import MagicMock, call, patch

from config import ACTION_REPEAT, EVAL_EPSILON, EVAL_MAX_FRAMES, RANDOM_ACTION_REPEAT
from evaluate import LIFE_LOSS_DELAY_SECONDS, evaluate, play


class TestEvaluate(unittest.TestCase):
    def run_evaluation(self, render, timeout=False, weights=None):
        env = MagicMock()
        env.action_space.n = 4
        env.reset.return_value = ("start", {"lives": 5})
        env.step.side_effect = [
            ("frame1", 1, False, False, {"lives": 5}),
            ("lost1", 0, False, False, {"lives": 4}),
            ("frame2", 2, False, False, {"lives": 4}),
            ("lost2", 0, False, False, {"lives": 3}),
            ("frame3", 3, False, False, {"lives": 3}),
            ("end", 4, not timeout, timeout, {"lives": 0 if not timeout else 2}),
        ]
        timeline = MagicMock()
        timeline.attach_mock(env.step, "step")
        with patch("evaluate.environment") as environment, patch("evaluate.sleep") as sleep, \
                patch("evaluate.network"), patch("evaluate.torch.load"), \
                patch("evaluate.select_action", return_value=2) as select:
            environment.return_value.__enter__.return_value = env
            timeline.attach_mock(sleep, "sleep")
            scores = evaluate(weights, "cpu", 1, 1000, render)
            environment.assert_called_once_with(render=render,
                action_repeat=ACTION_REPEAT if weights else RANDOM_ACTION_REPEAT,
                max_frames=EVAL_MAX_FRAMES)
            self.assertTrue(all(c.args[3] == EVAL_EPSILON for c in select.call_args_list))
        env.reset.assert_called_once_with(seed=1000, random_start=True)
        return scores, timeline.mock_calls

    def test_render_pauses_only_after_nonfinal_life_loss_and_never_forces_fire(self):
        scores, timeline = self.run_evaluation(render=True, weights="weights.pt")
        self.assertEqual(scores, [10])
        self.assertEqual(timeline, [
            call.step(2), call.step(2), call.sleep(LIFE_LOSS_DELAY_SECONDS),
            call.step(2), call.step(2), call.sleep(LIFE_LOSS_DELAY_SECONDS),
            call.step(2), call.step(2),
        ])

    def test_headless_evaluation_has_no_delay(self):
        scores, timeline = self.run_evaluation(render=False)
        self.assertEqual(scores, [10])
        self.assertEqual(timeline, [call.step(2)] * 6)

    def test_timeout_does_not_delay_relaunch(self):
        scores, timeline = self.run_evaluation(render=True, timeout=True)
        self.assertEqual(scores, [10])
        self.assertEqual(timeline.count(call.sleep(LIFE_LOSS_DELAY_SECONDS)), 2)
        self.assertEqual(timeline[-1], call.step(2))

    def test_evaluation_caps_game_length_and_keeps_score(self):
        env = MagicMock()
        env.action_space.n = 4
        env.reset.return_value = ("start", {"lives": 5})
        env.step.return_value = ("frame", 3, False, False, {"lives": 5})
        with patch("evaluate.environment") as environment, patch("evaluate.select_action", return_value=2):
            environment.return_value.__enter__.return_value = env
            scores = play(MagicMock(), "cpu", 1, episodes=1, max_frames=8)
        self.assertEqual(scores, [6])
        self.assertEqual(env.step.call_count, 2)

    def test_periodic_validation_counts_only_finished_games(self):
        env = MagicMock()
        env.action_space.n = 4
        env.reset.return_value = ("start", {"lives": 5})
        env.step.side_effect = [
            ("frame", 2, False, False, {"lives": 5}),
            ("end", 3, True, False, {"lives": 0}),
            ("frame", 9, False, False, {"lives": 5}),
        ]
        with patch("evaluate.environment") as environment, patch("evaluate.select_action", return_value=2):
            environment.return_value.__enter__.return_value = env
            scores = play(MagicMock(), "cpu", 1, step_budget=3, max_frames=None)
        self.assertEqual(scores, [5])
        self.assertEqual(env.step.call_count, 3)
