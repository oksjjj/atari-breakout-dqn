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
        rng.integers.side_effect = [0, 0, 0, 1, 0, 0]
        escape = PaddleEscape(game(), rng)
        snapshot = ale.cloneSystemState()
        lives = ale.lives()
        offsets = []
        directions = []
        for _ in range(2):
            ale.restoreSystemState(snapshot)
            for _ in range(16):
                ram = ale.getRAM()
                move = escape.choose(live, 0)
                np.testing.assert_array_equal(ale.getRAM(), ram)
                ale.act(actions[move])
                if ale.getRAM()[101] < ram[101]:
                    directions.append(int(ale.getRAM()[99]) - int(ram[99]))
                    offsets.append(int(ram[99]) - int(ram[72]))
                    break
            for _ in range(12):
                ale.act(actions[0])
            self.assertEqual(ale.lives(), lives)
            self.assertLess(int(ale.getRAM()[101]), 170)
        self.assertEqual(len(offsets), 2)
        self.assertNotEqual(*offsets)
        self.assertLess(directions[0] * directions[1], 0)

    @patch("paddle_escape.ball_row", side_effect=[178, 179] * 4)
    @patch("paddle_escape.movements", return_value=[(0,), (2,), (3,), (2,), (3,), (0,)])
    @patch("paddle_escape.contact")
    def test_uniform_direction_angle_and_position(self, contact, movements, row):
        live = game()
        live.raw = [None, None]
        rng = Mock()
        rng.integers.side_effect = [0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0]
        escape = PaddleEscape(game(), rng)
        # 첫 위치가 중복되고 왼쪽 후보가 많아도 방향은 두 개로만 추첨한다.
        contact.side_effect = [(-1, 1, 10, 1), (-1, 1, 20, 1), (-1, 1, 10, 1),
                               (-1, 2, 10, 1), (1, 1, 30, 1), None] * 4
        self.assertEqual([escape.choose(live, 0) for _ in range(4)], [2, 2, 2, 3])
        self.assertEqual([c.args[0] for c in rng.integers.call_args_list],
                         [2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 1, 1])

    def test_render_candidates(self):
        from paddle_escape import movements, render_movements
        plans = set(render_movements(0, np.random.default_rng(2)))
        self.assertEqual(len(plans), 5)
        self.assertTrue(plans <= set(movements(0)))
        self.assertTrue(all((m,) * 16 in plans for m in (0, 2, 3)))

    def test_render_keeps_contact_control(self):
        from playback import play
        with (
            patch("playback.environment") as factory,
            patch("playback.game_window"),
            patch("playback.STALL_LIMIT", 1),
            patch("playback.STALL_STEPS", 1),
            patch("playback.stall_epsilon", return_value=.10) as fallback,
            patch("playback.PaddleEscape") as escape,
            patch("playback.select_action", return_value=0) as select,
        ):
            live = factory.return_value.__enter__.return_value
            info = {"lives": 3}
            live.reset.return_value = (None, info)
            live.step.return_value = (None, 0, False, False, info)
            with patch("builtins.print") as log:
                play(object(), "cpu", 17, step_budget=2, render=True)
                self.assertTrue(escape.call_args.kwargs["fast_render"])
                self.assertFalse(escape.call_args.kwargs["diagnostics"])
                self.assertFalse(any(str(c.args[0]).startswith("[ESCAPE]") for c in log.call_args_list))
                play(object(), "cpu", 17, step_budget=2, render=True, escape_log=True)
                self.assertTrue(escape.call_args.kwargs["diagnostics"])
                self.assertTrue(any(str(c.args[0]).startswith("[ESCAPE] active") for c in log.call_args_list))
            fallback.assert_not_called()
            self.assertEqual(select.call_args.args[3], 0)
            self.assertIs(live.step.call_args.kwargs["frame_control"], escape.return_value)

    def test_reverse_moves(self):
        from paddle_escape import movements
        plans = set(movements(0))
        self.assertIn((2,) * 8 + (3,) * 8, plans)
        self.assertIn((3,) * 8 + (2,) * 8, plans)
        self.assertTrue(all(len(plan) == 16 for plan in plans))

    @patch("paddle_escape.ball_row", side_effect=[178, 179] * 3)
    @patch("paddle_escape.movements", return_value=[(2,), (3,)])
    @patch("paddle_escape.contact")
    def test_only_route_and_empty(self, contact, moves, row):
        live = game()
        live.raw = [None, None]
        escape = PaddleEscape(game(), np.random.default_rng(1), diagnostics=True)
        contact.side_effect = [(1, 1, 10, 1), None] * 2 + [None, None]
        with patch("builtins.print") as log:
            self.assertEqual([escape.choose(live, 0) for _ in range(3)], [2, 2, 0])
        self.assertNotIn("excluded=", log.call_args_list[1].args[0])
        self.assertIn("directions=0", log.call_args.args[0])

    def test_reflection_near_wall(self):
        from paddle_escape import reflection
        ale = Mock()
        ale.getRAM.side_effect = [{99: x, 101: y} for x, y in
                                  [(12, 19), (14, 18), (12, 17), (10, 16)]]
        self.assertEqual(reflection(ale, 0, 10, 20), (1, 2))
        self.assertEqual(ale.act.call_count, 3)

    def test_frame_control_preserves_observation_interval(self):
        from atari import environment

        with environment() as live:
            live.reset(seed=17)
            previous = list(live.history)
            control = Mock()
            control.choose.side_effect = [2, 0, 3, 0]
            with patch.object(live, "_advance", wraps=live._advance) as advance:
                live.step(2, frame_control=control)
                self.assertEqual([c.args[0] for c in advance.call_args_list], [2, 0, 3, 0])
            for old, new in zip(previous[1:], live.history):
                self.assertIs(old, new)

    def test_escape_score_restarts_greedy_immediately(self):
        from atari import environment
        from playback import play

        from unittest.mock import MagicMock
        for hit in range(1, 5):
            with environment() as live:
                with self.subTest(hit=hit):
                    live.reset(seed=17)
                    info = live.info
                    control = Mock()
                    control.choose.return_value = 3
                    # 점수 직후의 관측을 다음 정책 입력으로 전달하는지 확인한다.
                    states = [object(), object(), object()]
                    frames = [(0, False, False, info)] * 4
                    frames += [(0, False, False, info)] * (hit - 1)
                    frames += [(1, False, False, info)] + [(0, False, False, info)] * 4
                    with (
                        patch("playback.STALL_STEPS", 1),
                        patch("playback.environment", side_effect=[MagicMock(__enter__=Mock(return_value=live)), MagicMock()]),
                        patch("playback.PaddleEscape", return_value=control),
                        patch("playback.select_action", side_effect=[0, 0, 2]) as select,
                        patch.object(live, "reset", return_value=(None, info)),
                        patch.object(live, "_advance", side_effect=frames) as advance,
                        patch.object(live, "_observation", side_effect=states),
                    ):
                        play(object(), "cpu", 17, step_budget=3)
                    self.assertIs(select.call_args_list[2].args[1], states[1])
                    self.assertEqual([c.args[0] for c in advance.call_args_list],
                                     [0] * 4 + [3] * hit + [2] * 4)

    def test_no_intervention_when_ball_is_rising(self):
        live = game()
        for y in (175, 173):
            frame = np.zeros((210, 160, 3), dtype=np.uint8)
            frame[y, 40, 0] = 200
            live.raw.append(frame)
        self.assertEqual(PaddleEscape(game(), np.random.default_rng(0)).choose(live, 3), 3)
