"""Breakout 전용 무득점 탈출. 실제 게임과 분리한 ALE에서 패들 충돌을 확인한다."""
from collections import deque
from itertools import product

import numpy as np


def ball_row(frame):
    # 원본 210x160 화면에서 벽과 패들(189행)을 제외한 하단의 빨간 공.
    rows = np.flatnonzero((frame[140:189, 8:152, 0] == 200).any(axis=1))
    return 140 + int(rows[0]) if rows.size else None


PLAN_STEPS = 3


def movements(noop):
    """정지·오른쪽·왼쪽으로 이루어진 3스텝 행동 조합 27개."""
    return product((noop, 2, 3), repeat=PLAN_STEPS)


def contact(ale, actions, plan, repeat):
    """반사 직전의 상대 위치와 충돌을 포함하는 행동 스텝 수를 반환한다."""
    lives = ale.lives()
    ram = ale.getRAM()
    for count, move in enumerate(plan, 1):
        for _ in range(repeat):
            # Breakout RAM의 공 x, y와 패들 x.
            x, y, paddle = int(ram[99]), int(ram[101]), int(ram[72])
            ale.act(actions[move])
            ram = ale.getRAM()
            if not ram[101] or ale.lives() != lives or ale.game_over():
                return None
            if int(ram[101]) < y:
                return x - paddle, count
    return None


class PaddleEscape:
    def __init__(self, simulator, rng):
        self.ale = simulator.env.unwrapped.ale
        self.actions = self.ale.getMinimalActionSet()
        self.rng = rng
        self.pending = deque()

    def choose(self, env, greedy):
        if self.pending:
            return self.pending.popleft()

        before, now = map(ball_row, env.raw)
        if before is None or now is None or now <= before:
            return greedy
        # 패들까지 거리가 멀면 시뮬레이션을 생략한다.
        if now + PLAN_STEPS * env.action_repeat * (now - before) < 185:
            return greedy

        snapshot = env.env.unwrapped.ale.cloneSystemState()
        positions = {}
        for plan in movements(env.noop):
            self.ale.restoreSystemState(snapshot)
            hit = contact(self.ale, self.actions, plan, env.action_repeat)
            if hit is not None:
                offset, count = hit
                positions.setdefault(offset, plan[:count])

        if not positions:
            return greedy
        # 같은 충돌 위치를 만드는 움직임이 많아도 위치별 확률은 동일하다.
        plans = tuple(positions.values())
        self.pending.extend(plans[int(self.rng.integers(len(plans)))])
        return self.pending.popleft()
