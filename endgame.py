"""학습용 Breakout 벽돌 수 판정과 후반부 행동 제어."""
from fractions import Fraction

import numpy as np

from atari import ACTION_REPEAT, CLEAR_SCORE
from paddle_escape import PaddleEscape


STEPS_PER_SECOND = 60 // ACTION_REPEAT
STALL_STEPS = 6 * STEPS_PER_SECOND
EXPLORATION = {120 * STEPS_PER_SECOND: 0.01, 180 * STEPS_PER_SECOND: 0.05,
               240 * STEPS_PER_SECOND: 0.10}


def stall_epsilon(scoreless):
    """마지막 득점 또는 생명 손실 이후 게임 시간에 따른 최소 탐색률."""
    for threshold in reversed(EXPLORATION):
        if scoreless >= threshold:
            return EXPLORATION[threshold]
    return 0.0


def game_status(env, scoreless):
    return (f"score={env.episode_score:g} lives={env.info['lives']} "
            f"bricks={brick_count(env.raw[-1])} stall={scoreless // STEPS_PER_SECOND:,}s")


WALL_SCORE = CLEAR_SCORE // 2
BRICK_LIMIT = 10


def brick_count(rgb):
    # ALE 원본 화면의 6행 × 18열. 공이 빈 칸을 지나가도 벽돌로 세지 않는다.
    cells = rgb[57:93, 8:152, 0].reshape(6, 6, 18, 8)
    return int(np.count_nonzero(np.count_nonzero(cells, axis=(1, 3)) >= 24))


def second_wall(score, rgb):
    # 마지막 벽돌 파괴와 새 벽 출현 사이에는 점수만으로 판별할 수 없다.
    return score > WALL_SCORE or (score == WALL_SCORE and brick_count(rgb) > BRICK_LIMIT)


class Endgame:
    def __init__(self, simulator, rng, saved=None):
        saved = saved or {}
        self.escape = PaddleEscape(simulator, rng)
        self.escape.pending.extend(saved.get("pending", ()))
        if saved.get("previous") is not None:
            direction, num, den = saved["previous"]
            self.escape.previous = (direction, Fraction(num, den))
        self.scoreless = saved.get("scoreless", 0)
        self.assisting = saved.get("assisting", False)
        self.stage2 = saved.get("stage2", False)

    def snapshot(self):
        previous = None
        if self.escape.previous is not None:
            direction, slope = self.escape.previous
            previous = (direction, slope.numerator, slope.denominator)
        return dict(previous=previous, scoreless=self.scoreless, assisting=self.assisting,
                    pending=list(self.escape.pending), stage2=self.stage2)

    def policy(self, env, epsilon, replay, state):
        score = env.episode_score
        self.stage2 |= second_wall(score, env.raw[-1])
        # 벽돌 하나는 최대 7점이므로 초반에는 화면 검사 생략.
        target = CLEAR_SCORE if self.stage2 else WALL_SCORE
        late = (0 < target - score <= 7 * BRICK_LIMIT
                and 0 < brick_count(env.raw[-1]) <= BRICK_LIMIT)
        fallback = stall_epsilon(self.scoreless)
        assist = late and self.scoreless >= STALL_STEPS and not fallback
        if assist and not self.assisting:
            replay.begin_escape(state)
        elif self.assisting and not assist:
            replay.restore_history(state)
            self.escape.reset()
        self.assisting = assist
        # 프레임 제어가 끝나면 실제 4프레임 행동을 다시 리플레이에 기록한다.
        return max(fallback, 0.0 if late else epsilon), (self.escape if assist else None)

    def record(self, replay, state, action, reward, nxt, boundary):
        if not self.assisting:
            replay.add(state, action, reward, nxt, boundary)
        if reward > 0 or boundary:
            if self.assisting and not boundary:
                replay.restore_history(nxt)
            self.assisting = False
            self.escape.reset()
            self.scoreless = 0
        else:
            self.scoreless += 1
