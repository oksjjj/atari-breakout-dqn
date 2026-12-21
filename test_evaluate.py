import unittest
from unittest.mock import MagicMock, call, patch

from evaluate import LIFE_LOSS_DELAY_SECONDS, evaluate


class TestEvaluate(unittest.TestCase):
    def run_evaluation(self, render, timeout=False, weights=None):
        env = MagicMock()
        env.unwrapped.get_action_meanings.return_value = ["NOOP", "FIRE", "RIGHT", "LEFT"]
        env.action_space.sample.return_value = 2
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
                patch("evaluate.greedy", return_value=2):
            environment.return_value.__enter__.return_value = env
            timeline.attach_mock(sleep, "sleep")
            scores = evaluate(weights, "cpu", 1, 1000, render)
            environment.assert_called_once_with(render)
        env.reset.assert_called_once_with(seed=1000)
        return scores, timeline.mock_calls

    def test_render_pauses_before_relaunch_only(self):
        scores, timeline = self.run_evaluation(render=True, weights="weights.pt")
        self.assertEqual(scores, [10])
        self.assertEqual(timeline, [
            call.step(1), call.step(2), call.sleep(LIFE_LOSS_DELAY_SECONDS),
            call.step(1), call.step(2), call.sleep(LIFE_LOSS_DELAY_SECONDS),
            call.step(1), call.step(2),
        ])

    def test_headless_evaluation_has_no_delay(self):
        scores, timeline = self.run_evaluation(render=False)
        self.assertEqual(scores, [10])
        self.assertEqual(timeline, [call.step(1), call.step(2)] * 3)

    def test_timeout_does_not_delay_relaunch(self):
        scores, timeline = self.run_evaluation(render=True, timeout=True)
        self.assertEqual(scores, [10])
        self.assertEqual(timeline.count(call.sleep(LIFE_LOSS_DELAY_SECONDS)), 2)
        self.assertEqual(timeline[-1], call.step(2))
