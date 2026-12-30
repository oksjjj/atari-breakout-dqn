"""Breakout 전용 무득점 탈출. 실제 게임과 분리한 ALE에서 패들 충돌을 확인한다."""
from collections import deque
from fractions import Fraction

import numpy as np


def ball_row(frame):
    # 원본 210x160 화면에서 벽과 패들(189행)을 제외한 하단의 빨간 공.
    rows = np.flatnonzero((frame[120:189, 8:152, 0] == 200).any(axis=1))
    return 120 + int(rows[0]) if rows.size else None


LOOKAHEAD = 16


def movements(noop):
    """한 프레임 단위의 출발·정지·역방향 전환을 제한된 후보로 비교한다."""
    yield (noop,) * LOOKAHEAD
    for direction, opposite in ((2, 3), (3, 2)):
        yield (direction,) * LOOKAHEAD
        for n in range(1, LOOKAHEAD):
            rest = LOOKAHEAD - n
            yield (direction,) * n + (noop,) * rest
            yield (noop,) * n + (direction,) * rest
            yield (direction,) * n + (opposite,) * rest


def reflection(ale, noop, x, y):
    """충돌 프레임부터 4프레임의 수평/수직 이동량으로 반사각을 구분한다."""
    direction = horizontal = vertical = 0
    for i in range(4):
        if i:
            ale.act(noop)
        ram = ale.getRAM()
        nx, ny = int(ram[99]), int(ram[101])
        dx = nx - x
        # 가까운 벽에서 다시 튕겨도 최초 방향과 누적 이동 거리를 사용한다.
        if not direction and dx:
            direction = 1 if dx > 0 else -1
        horizontal += abs(dx)
        vertical += abs(ny - y)
        x, y = nx, ny
    # 첫 프레임에 y가 감소한 경우에만 호출하므로 분모는 양수다.
    return direction, Fraction(horizontal, vertical)


def contact(ale, actions, plan):
    """반사 방향, 기울기, 상대 충돌 위치와 실제 제어에 필요한 프레임 수를 반환한다."""
    lives = ale.lives()
    ram = ale.getRAM()
    for count, move in enumerate(plan, 1):
        # Breakout RAM의 공 x, y와 패들 x. 좌표계 간 고정 오프셋은 구분에 영향이 없다.
        x, y, paddle = int(ram[99]), int(ram[101]), int(ram[72])
        ale.act(actions[move])
        ram = ale.getRAM()
        if not ram[101] or ale.lives() != lives or ale.game_over():
            return None
        if int(ram[101]) < y:
            direction, slope = reflection(ale, actions[0], x, y)
            return direction, slope, x - paddle, count
    return None


class PaddleEscape:
    def __init__(self, simulator, rng, *, diagnostics=False):
        self.ale = simulator.env.unwrapped.ale
        self.actions = self.ale.getMinimalActionSet()
        self.rng = rng
        self.pending = deque()
        self.diagnostics = diagnostics
        self.previous = None
        self.reported_empty = False

    def reset(self):
        self.pending.clear()
        self.previous = None
        self.reported_empty = False

    def choose(self, env, greedy):
        if self.pending:
            return self.pending.popleft()

        before, now = map(ball_row, env.raw)
        if before is None or now is None or now <= before:
            return greedy
        # 패들까지 거리가 멀면 시뮬레이션을 생략한다.
        if now + LOOKAHEAD * (now - before) < 185:
            return greedy

        snapshot = env.env.unwrapped.ale.cloneSystemState()
        directions = {}
        for plan in movements(env.noop):
            self.ale.restoreSystemState(snapshot)
            hit = contact(self.ale, self.actions, plan)
            if hit is not None:
                direction, slope, offset, count = hit
                angles = directions.setdefault(direction, {})
                positions = angles.setdefault(slope, {})
                positions.setdefault(offset, plan[:count])

        if not directions:
            if self.diagnostics and not self.reported_empty:
                print("[ESCAPE] directions=0 angles=0 positions=0 | greedy", flush=True)
                self.reported_empty = True
            return greedy

        self.reported_empty = False
        num_dirs = len(directions)
        num_angles = sum(map(len, directions.values()))
        num_positions = sum(len(group) for angles in directions.values() for group in angles.values())
        # 직전 방향과 기울기가 모두 일치하는 경로만 제외한다. 유일한 경로는 보존한다.
        excluded = False
        if self.previous is not None and num_angles > 1:
            last_dir, last_slope = self.previous
            if last_slope in directions.get(last_dir, {}):
                del directions[last_dir][last_slope]
                if not directions[last_dir]:
                    del directions[last_dir]
                excluded = True

        direction, angles = self._sample(directions)
        slope, positions = self._sample(angles)
        offset, plan = self._sample(positions)
        self.previous = (direction, slope)
        self.pending.extend(plan)
        if self.diagnostics:
            side = {-1: "left", 0: "vertical", 1: "right"}[direction]
            print(f"[ESCAPE] directions={num_dirs} angles={num_angles} positions={num_positions} "
                  f"| {side} slope={slope} offset={offset} excluded={excluded}", flush=True)
        return self.pending.popleft()

    def _sample(self, groups):
        options = tuple(groups.items())
        return options[int(self.rng.integers(len(options)))]
