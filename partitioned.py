"""판과 행동 직전 벽돌 수로 나눈 네 개의 독립적인 프레임 FIFO."""
import numpy as np
import torch

from atari import HISTORY_LENGTH, SCREEN_SIZE, pixels
from dqn import Replay
from endgame import BRICK_LIMIT


def capacities(size):
    small = size * 15 // 100
    return (size // 2 - small, small, size - size // 2 - small, small)


def bucket(stage2, bricks):
    return 2 * int(stage2) + int(bricks <= BRICK_LIMIT)


class PartitionedReplay(Replay):
    fields = ("frames", "start", "actions", "rewards", "terminal", "valid")

    def __init__(self, size, rng=None):
        super().__init__(size, rng)
        self.rings = []
        self.offsets = []
        self.active = None
        self.legacy = 0
        base = 0
        for capacity in capacities(size):
            # 기존 SQLite 블록과 같은 물리 배열을 공유한다. 프레임 복사 없음.
            ring = Replay(0, self.rng)
            ring.size = capacity
            for key in self.fields:
                setattr(ring, key, getattr(self, key)[base:base + capacity])
            self.rings.append(ring)
            self.offsets.append(base)
            base += capacity

    def usage(self):
        return [min(r.count, r.size) for r in self.rings]

    def occupied(self):
        # 구형 파일은 분류 정보가 없다. 아직 덮어쓰지 않은 슬롯만 보존한다.
        return [max(n, min(r.size, max(0, self.legacy - base)))
                for n, r, base in zip(self.usage(), self.rings, self.offsets)]

    def summary(self):
        used = self.usage()
        return " ".join(f"{name}={n:,}/{r.size:,}" for name, n, r in
                        zip(("s1", "s1_last10", "s2", "s2_last10"), used, self.rings)) + (
            f" legacy={sum(self.occupied()) - sum(used):,}")

    def route(self, index, state):
        if self.active == index:
            return
        if self.active is not None:
            # 구간 변경은 생명 손실이 아니다. 직전 행동의 실제 다음 화면을 남긴다.
            self.rings[self.active].begin_escape(state)
        self.active = index
        self.rings[index].restore_history(state)

    def add(self, state, action, reward, nxt, terminated, truncated=False):
        if self.active is None:
            raise RuntimeError("리플레이 저장 구간을 먼저 선택하세요.")
        self.rings[self.active].add(state, action, reward, nxt, terminated, truncated)
        if terminated or truncated:
            self.active = None

    def begin_escape(self, state):
        if self.active is not None:
            self.rings[self.active].begin_escape(state)
            self.active = None

    def metadata(self):
        return dict(active=self.active, legacy=self.legacy,
                    rings=[(r.size, r.count, r.first) for r in self.rings])

    def resume(self, data):
        meta = data.get("partitions")
        if meta is None:
            self.legacy = data["count"]
            return
        if [v[0] for v in meta["rings"]] != list(capacities(self.size)):
            raise ValueError("저장된 리플레이 구간 용량이 일치하지 않습니다.")
        self.legacy, self.active = meta["legacy"], meta["active"]
        for r, (_, count, first) in zip(self.rings, meta["rings"]):
            r.count, r.first = count, first

    def _ranges(self):
        # (원본 버퍼, 물리 시작점, 논리 시작점, 논리 끝점). 구간을 넘는 이력은 제외한다.
        for base, ring, used in zip(self.offsets, self.rings, self.occupied()):
            lo = max(0, ring.count - ring.size)
            if lo:
                lo += HISTORY_LENGTH - 1
            if lo < ring.count - 1:
                yield ring, base, lo, ring.count - 1
            if self.legacy and ring.count < used:
                # 구형 FIFO의 순환 위치 양쪽을 원래의 절대 인덱스로 환산한다.
                for epoch in (self.legacy // self.size - 1, self.legacy // self.size):
                    origin = epoch * self.size + base
                    lo = max(0, self.legacy - self.size, origin + ring.count) + HISTORY_LENGTH - 1
                    hi = min(self.legacy, origin + used) - 1
                    if lo < hi:
                        yield self, 0, lo, hi

    def _draw(self, batch):
        # 각 구간의 유효 행동 수에 비례하도록 전체 후보에서 균등 추출한다.
        ranges = list(self._ranges())
        ends = np.cumsum([hi - lo for _, _, lo, hi in ranges])
        if not ranges:
            raise ValueError("리플레이 이력이 부족합니다.")
        chosen = []
        remaining = batch
        for _ in range(64):
            draws = self.rng.integers(int(ends[-1]), size=remaining)
            ids = np.searchsorted(ends, draws, side="right")
            for k, (ring, base, lo, hi) in enumerate(ranges):
                idx = draws[ids == k] + (hi - ends[k])
                idx = idx[ring.valid[idx % ring.size]]
                if len(idx):
                    chosen.append((ring, base, idx))
                    remaining -= len(idx)
            if not remaining:
                return chosen
        raise ValueError("리플레이에 유효한 행동이 부족합니다.")

    def batch(self, groups, device):
        # 구간별로 복원한 후 섞어서 512개 캐시의 각 미니배치에 고르게 분산한다.
        n = sum(len(idx) for _, _, idx in groups)
        order = self.rng.permutation(n)
        slots = np.empty(n, np.int64)
        states = np.empty((n, HISTORY_LENGTH, SCREEN_SIZE, SCREEN_SIZE), np.uint8)
        following = np.empty_like(states)
        pos = 0
        for ring, base, idx in groups:
            rows = order[pos:pos + len(idx)]
            slots[rows] = base + idx % ring.size
            states[rows] = ring._stack(idx)
            following[rows] = ring._stack(idx + 1)
            pos += len(idx)
        return (pixels(states, device), pixels(following, device),
                torch.as_tensor(self.actions[slots], device=device),
                torch.as_tensor(self.rewards[slots], device=device),
                torch.as_tensor(self.terminal[slots], dtype=torch.float32, device=device))
