"""학습용 Breakout 벽돌 수 판정과 무득점 시간 기록."""

import numpy as np

from atari import ACTION_REPEAT, CLEAR_SCORE


STEPS_PER_SECOND = 60 // ACTION_REPEAT
STALL_LIMIT = 300 * STEPS_PER_SECOND
STALL_STEPS = 6 * STEPS_PER_SECOND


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
    def __init__(self, saved=None):
        saved = saved or {}
        self.scoreless = saved.get("scoreless", 0)
        self.stage2 = saved.get("stage2", False)

    def discard_stalled(self, replay, state):
        # 마지막 행동의 도착 화면을 저장해 새 게임과 이력을 분리한다.
        replay.begin_escape(state)
        self.scoreless = 0
        self.stage2 = False

    def snapshot(self):
        return dict(scoreless=self.scoreless, stage2=self.stage2)

    def record(self, replay, state, action, reward, nxt, boundary):
        replay.add(state, action, reward, nxt, boundary)
        self.scoreless = 0 if reward > 0 or boundary else self.scoreless + 1
