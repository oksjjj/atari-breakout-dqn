"""Breakout 전용 무득점 탈출. 실제 게임과 분리한 ALE에서 패들 충돌을 확인한다."""
from itertools import product

import numpy as np


def ball_row(frame):
    # 원본 210x160 화면에서 벽과 패들(189행)을 제외한 하단의 빨간 공.
    rows = np.flatnonzero((frame[140:189, 8:152, 0] == 200).any(axis=1))
    return 140 + int(rows[0]) if rows.size else None


def rebound(ale, actions, pair, repeat):
    """두 행동 안에 공을 받아낸 경우에만 반사 후의 수평 경로를 반환한다."""
    # Breakout ROM의 공 좌표. 화면 좌표와의 차이는 이동 방향에 영향을 주지 않는다.
    previous = int(ale.getRAM()[101])
    lives = ale.lives()
    bounced = False
    for action in pair:
        for _ in range(repeat):
            ale.act(actions[action])
            y = int(ale.getRAM()[101])
            if not y or ale.lives() != lives or ale.game_over():
                return None
            if y < previous:
                bounced = True
            previous = y
    if not bounced:
        return None
    # 벽 근처에서도 서로 다른 반사각을 구분하도록 여러 프레임을 비교한다.
    path = []
    for _ in range(4):
        ale.act(actions[0])
        path.append(int(ale.getRAM()[99]))
    return tuple(path)


class PaddleEscape:
    def __init__(self, simulator):
        self.ale = simulator.env.unwrapped.ale
        self.actions = self.ale.getMinimalActionSet()
        self.pending = None
        self.tried = {}

    def choose(self, env, greedy):
        if self.pending is not None:
            action, self.pending = self.pending, None
            return action

        before, now = map(ball_row, env.raw)
        if before is None or now is None or now <= before or now < 155:
            return greedy

        # FIRE는 비행 중 NOOP와 같다. 첫 행동은 현재 정책을 우선한다.
        first = env.noop if greedy == env.fire else greedy
        moves = list(dict.fromkeys([first, env.noop, 2, 3]))
        snapshot = env.env.unwrapped.ale.cloneSystemState()
        routes = {}
        for pair in product(moves, (env.noop, 2, 3)):
            self.ale.restoreSystemState(snapshot)
            path = rebound(self.ale, self.actions, pair, env.action_repeat)
            if path is not None:
                routes.setdefault(path, pair)

        if not routes:
            return greedy

        # 충돌 지점별로 덜 시도한 경로를 우선한다. 첫 개입에서는 기본 경로를 피한다.
        key = tuple(sorted(routes))
        counts = self.tried.setdefault(key, {})
        baseline = next(iter(routes))
        path = min(routes, key=lambda p: (counts.get(p, 0), p == baseline))
        counts[path] = counts.get(path, 0) + 1
        action, self.pending = routes[path]
        return action
