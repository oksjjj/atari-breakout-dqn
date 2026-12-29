import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import ale_py
import ale_py.roms
import numpy as np

from paddle_escape import PaddleEscape


def game():
    ale = ale_py.ALEInterface()
    ale.setInt("frame_skip", 1)
    ale.setFloat("repeat_action_probability", 0.0)
    ale.loadROM(ale_py.roms.get_rom_path("breakout"))
    return SimpleNamespace(env=SimpleNamespace(unwrapped=SimpleNamespace(ale=ale)),
                           raw=[], action_repeat=4, noop=0, fire=1)


class TestPaddleEscape(unittest.TestCase):
    def test_changes_rebound_without_losing_life(self):
        live = game()
        ale = live.env.unwrapped.ale
        actions = ale.getMinimalActionSet()
        for i in range(59):
            ale.act(actions[1 if i == 1 else 2 if i >= 50 else 0])
            if i >= 57:
                live.raw.append(ale.getScreenRGB().copy())
        rng = Mock()
        rng.integers.side_effect = [0, 1]
        escape = PaddleEscape(game(), rng)
        snapshot = ale.cloneSystemState()
        lives = ale.lives()
        offsets = []
        for _ in range(2):
            ale.restoreSystemState(snapshot)
            for frame in range(8):
                ram = ale.getRAM()
                if frame % 4 == 0:
                    move = escape.choose(live, 0)
                np.testing.assert_array_equal(ale.getRAM(), ram)
                ale.act(actions[move])
                if ale.getRAM()[101] < ram[101]:
                    offsets.append(int(ram[99]) - int(ram[72]))
                    break
            for _ in range(12):
                ale.act(actions[0])
            self.assertEqual(ale.lives(), lives)
            self.assertLess(int(ale.getRAM()[101]), 170)
        self.assertEqual(len(offsets), 2)
        self.assertNotEqual(*offsets)

    @patch("paddle_escape.ball_row", side_effect=[178, 179] * 3)
    @patch("paddle_escape.movements", return_value=[(0,), (2,), (3,), (2,)])
    @patch("paddle_escape.contact")
    def test_uniform_positions(self, contact, movements, row):
        live = game()
        live.raw = [None, None]
        rng = Mock()
        rng.integers.side_effect = [1, 1, 0]
        escape = PaddleEscape(game(), rng)
        contact.side_effect = [(10, 1), (10, 1), (20, 1), None] * 3
        self.assertEqual([escape.choose(live, 0) for _ in range(3)], [3, 3, 0])
        self.assertEqual([c.args for c in rng.integers.call_args_list], [(2,)] * 3)

    def test_plans_cover_three_steps(self):
        from paddle_escape import movements, contact
        plans = set(movements(0))
        self.assertEqual(len(plans), 27)
        ale = Mock()
        ale.getRAM.return_value = [1] * 128
        ale.game_over.return_value = False
        self.assertIsNone(contact(ale, range(4), (2, 0, 3), 4))
        self.assertEqual([c.args[0] for c in ale.act.call_args_list], [2]*4 + [0]*4 + [3]*4)

    def test_score_keeps_four_frame_interval(self):
        from atari import environment

        with environment() as live:
            live.reset(seed=17)
            for hit in range(4):
                control = Mock()
                control.choose.return_value = 3
                frames = [(int(i == hit), False, False, live.info) for i in range(8)]
                with patch.object(live, "_advance", side_effect=frames) as advance:
                    self.assertEqual(live.step(2, frame_control=control)[1], 1)
                    live.step(2)
                control.choose.assert_called_once_with(live, 2)
                self.assertEqual([c.args[0] for c in advance.call_args_list], [3]*4 + [2]*4)

    def test_no_intervention_when_ball_is_rising(self):
        live = game()
        for y in (175, 173):
            frame = np.zeros((210, 160, 3), dtype=np.uint8)
            frame[y, 40, 0] = 200
            live.raw.append(frame)
        self.assertEqual(PaddleEscape(game(), np.random.default_rng(0)).choose(live, 3), 3)
