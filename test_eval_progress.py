import unittest
from unittest.mock import MagicMock, patch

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

    @patch("playback.PaddleEscape")
    @patch("playback.select_action", return_value=0)
    @patch("playback.environment")
    def test_eval_keeps_render_policy_past_300_seconds(self, environment, select, escape):
        env = environment.return_value.__enter__.return_value
        environment.side_effect = [environment.return_value, MagicMock()]
        info = {"lives": 5}
        env.reset.return_value = (None, info)
        env.step.return_value = (None, 0, False, False, info)
        self.assertEqual(play(object(), "cpu", 10, step_budget=4502), [])
        env.reset.assert_called_once()
        self.assertIsNone(environment.call_args_list[0].kwargs["max_frames"])
        self.assertTrue(escape.call_args.kwargs["fast_render"])
        self.assertTrue(all(c.args[3] == 0 for c in select.call_args_list))
        self.assertIsNone(env.step.call_args_list[89].kwargs["frame_control"])
        self.assertTrue(all(c.kwargs["frame_control"] is escape.return_value
                            for c in env.step.call_args_list[90:]))

    @patch("playback.game_status", return_value="stall=360s")
    @patch("playback.PaddleEscape")
    @patch("playback.select_action", return_value=0)
    @patch("playback.environment")
    def test_skip_at_360_seconds(self, environment, select, escape, status):
        env = environment.return_value.__enter__.return_value
        environment.side_effect = [environment.return_value, MagicMock()]
        info = {"lives": 5}
        env.reset.return_value = (None, info)
        env.step.side_effect = [(None, 0, False, False, info)] * 5400 + [(None, 7, True, False, info)]
        with patch("builtins.print") as log:
            scores = play(object(), "cpu", 10, step_budget=5401)
        self.assertEqual(scores, [7])
        self.assertEqual(scores.skipped, 1)
        status.assert_called_once_with(env, 5400)
        log.assert_called_once_with("[STALL] eval stall=360s | skipped", flush=True)
        self.assertEqual([c.kwargs["seed"] for c in env.reset.call_args_list], [10, 11])

    @patch("playback.EVAL_STALL_LIMIT", 2)
    @patch("playback.game_status", return_value="stall")
    @patch("playback.select_action", return_value=0)
    @patch("playback.environment")
    def test_all_skipped_or_render(self, environment, select, status):
        env = environment.return_value.__enter__.return_value
        info = {"lives": 5}
        env.reset.return_value = (None, info)
        env.step.return_value = (None, 0, False, False, info)
        with patch("builtins.print"):
            scores = play(object(), "cpu", 1, episodes=2)
        self.assertEqual(scores, [])
        self.assertEqual(scores.skipped, 2)
        with patch("playback.game_window"):
            rendered = play(object(), "cpu", 1, step_budget=4, render=True)
        self.assertEqual(rendered.skipped, 0)
