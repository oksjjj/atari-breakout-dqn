import unittest
from unittest.mock import patch

from playback import play


class EvalProgressTest(unittest.TestCase):
    @patch("playback.environment")
    @patch("builtins.print")
    def test_completed_scores_only(self, output, environment):
        env = environment.return_value.__enter__.return_value
        env.reset.return_value = (None, {})
        env.step.side_effect = [(None, 1, i in (4, 7), False, {}) for i in range(1, 11)]
        scores = play(None, "cpu", 1, actor=lambda state: 0, step_budget=10,
                      progress_label="[EVAL]")
        self.assertEqual(scores, [4, 3])
        self.assertEqual([c.args[0] for c in output.call_args_list], [
            "[EVAL] | started | budget=10",
            "[EVAL] |  20% | eval_mean=N/A n=0",
            "[EVAL] |  40% | eval_mean=4.00 n=1",
            "[EVAL] |  60% | eval_mean=4.00 n=1",
            "[EVAL] |  80% | eval_mean=3.50 n=2",
        ])
        self.assertTrue(all(c.kwargs["flush"] for c in output.call_args_list))

    @patch("playback.environment")
    @patch("builtins.print")
    def test_no_duplicate_progress_on_short_budget(self, output, environment):
        env = environment.return_value.__enter__.return_value
        env.reset.return_value = (None, {})
        env.step.return_value = (None, 1, False, False, {})
        self.assertEqual(play(None, "cpu", 1, actor=lambda state: 0, step_budget=1,
                              progress_label="[RECHECK]"), [])
        output.assert_called_once_with("[RECHECK] | started | budget=1", flush=True)

    @patch("playback.STALL_LIMIT", 2)
    @patch("playback.game_status", return_value="stall")
    @patch("playback.select_action", return_value=0)
    @patch("playback.environment")
    def test_skip_stalled_game_and_advance_seed(self, environment, select, status):
        env = environment.return_value.__enter__.return_value
        info = {"lives": 5}
        env.reset.return_value = (None, info)
        env.step.side_effect = [(None, 0, False, False, info)] * 2 + [(None, 7, True, False, info)]
        self.assertEqual(play(object(), "cpu", 10, episodes=2, verbose=False), [7])
        self.assertEqual([c.kwargs["seed"] for c in env.reset.call_args_list], [10, 11])
