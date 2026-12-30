import unittest
from collections import deque
from unittest.mock import Mock, patch

from train import log_behavior


class BehaviorLogTest(unittest.TestCase):
    @patch("builtins.print")
    def test_score_and_two_disjoint_windows(self, output):
        writer = Mock()
        scores = deque(maxlen=200)
        log_behavior(writer, scores, 1, 1234, 7, 250)
        output.assert_called_once_with(
            "step=1,234 episode=1 behavior_score=7 mean100=7.00 delta100=N/A length=250",
            flush=True)
        scores.extend([20] * 100 + [25] * 99)
        log_behavior(writer, scores, 201, 50000, 25, 310)
        self.assertIn("mean100=25.00 delta100=+5.00", output.call_args.args[0])
        writer.add_scalar.assert_any_call("episode/delta100", 5.0, 50000)
