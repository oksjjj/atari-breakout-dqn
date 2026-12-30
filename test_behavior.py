import unittest
from collections import deque
from unittest.mock import Mock, patch

from train import log_behavior


class BehaviorLogTest(unittest.TestCase):
    @patch("builtins.print")
    def test_score_and_two_disjoint_windows(self, output):
        writer = Mock()
        scores = deque(maxlen=200)
        stages = deque(maxlen=100)
        log_behavior(writer, scores, 1, 1234, 7, 250, stages, False)
        output.assert_called_once_with(
            "step=1,234 episode=1 behavior_score=7 mean100=7.00 delta100=N/A stage2_rate=0.0% clear_rate=0.0% length=250",
            flush=True)
        scores.extend([20] * 100 + [25] * 99)
        log_behavior(writer, scores, 201, 50000, 25, 310, stages, False)
        self.assertIn("mean100=25.00 delta100=+5.00", output.call_args.args[0])
        writer.add_scalar.assert_any_call("episode/delta100", 5.0, 50000)

    @patch("builtins.print")
    def test_recent_rates(self, output):
        scores = deque([864] + [432] * 99, maxlen=200)
        stages = deque([True] + [False] * 99, maxlen=100)
        log_behavior(Mock(), scores, 101, 8000, 433, 123, stages, True)
        self.assertIn("stage2_rate=1.0% clear_rate=0.0%", output.call_args.args[0])
        log_behavior(Mock(), scores, 102, 9000, 864, 456, stages, True)
        self.assertIn("stage2_rate=2.0% clear_rate=1.0%", output.call_args.args[0])
