import unittest
from types import SimpleNamespace

import ale_py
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
        escape = PaddleEscape(game())
        snapshot = ale.cloneSystemState()
        lives = ale.lives()
        paths = []
        for _ in range(2):
            ale.restoreSystemState(snapshot)
            first = escape.choose(live, 0)
            self.assertEqual(snapshot.serialize(), ale.cloneSystemState().serialize())
            for action in (first, escape.choose(live, 0)):
                for _ in range(4):
                    ale.act(actions[action])
            for _ in range(12):
                ale.act(actions[0])
            self.assertEqual(ale.lives(), lives)
            self.assertLess(int(ale.getRAM()[101]), 170)
            paths.append(int(ale.getRAM()[99]))
        self.assertNotEqual(*paths)

    def test_no_intervention_when_ball_is_rising(self):
        live = game()
        for y in (175, 173):
            frame = np.zeros((210, 160, 3), dtype=np.uint8)
            frame[y, 40, 0] = 200
            live.raw.append(frame)
        self.assertEqual(PaddleEscape(game()).choose(live, 3), 3)
