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
        self.assertEqual(output.call_count, 2)
        self.assertIn("score=  7", output.call_args_list[0].args[0])
        self.assertIn("delta100=N/A", output.call_args.args[0])
        scores.extend([20] * 100 + [25] * 99)
        log_behavior(writer, scores, 210, 50000, 25, 310, stages, False)
        self.assertIn("mean100= 25.00", output.call_args_list[-2].args[0])
        self.assertIn("delta100=+5.00", output.call_args.args[0])
        writer.add_scalar.assert_any_call("episode/delta100", 5.0, 50000)

    @patch("builtins.print")
    def test_recent_rates(self, output):
        scores = deque([864] + [432] * 99, maxlen=200)
        stages = deque([True] + [False] * 99, maxlen=100)
        log_behavior(Mock(), scores, 110, 8000, 433, 123, stages, True)
        self.assertIn("stage2=1.0% | clear=0.0%", output.call_args.args[0])
        log_behavior(Mock(), scores, 120, 9000, 864, 456, stages, True)
        self.assertIn("stage2=2.0% | clear=1.0%", output.call_args.args[0])

        output.reset_mock()
        log_behavior(Mock(), scores, 121, 9010, 1, 10, stages, False)
        self.assertEqual(output.call_count, 1)
        self.assertTrue(output.call_args.args[0].startswith("[EP]"))
