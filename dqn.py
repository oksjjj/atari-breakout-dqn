import numpy as np
import torch
from torch import nn

from atari import HISTORY_LENGTH, SCREEN_SIZE, pixels
from config import DISCOUNT, EPSILON_DECAY_STEPS, EPSILON_END, REPLAY_BUFFER_SIZE, TD_CLIP


class CenteredRMSprop(torch.optim.Optimizer):
    """공개 DQN 코드처럼 분산에 0.01을 더한 뒤 제곱근을 취한다."""

    def __init__(self, params, lr):
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["mean"] = torch.zeros_like(p)
                    state["square"] = torch.zeros_like(p)
                mean, square = state["mean"], state["square"]
                mean.mul_(0.95).add_(p.grad, alpha=0.05)
                square.mul_(0.95).addcmul_(p.grad, p.grad, value=0.05)
                denom = (square - mean.square()).clamp_min_(0).add_(0.01).sqrt_()
                p.addcdiv_(p.grad, denom, value=-group["lr"])


def epsilon_at(previous_steps, warmup):
    remaining = max(0.0, 1 - max(0, previous_steps - warmup) / EPSILON_DECAY_STEPS)
    return EPSILON_END + (1 - EPSILON_END) * remaining


class Replay:
    """관측 프레임 하나씩 저장하고 상태는 샘플링 때 복원한다."""

    def __init__(self, size, rng=None):
        self.size = size
        self.rng = np.random.default_rng() if rng is None else rng
        self.count = 0
        self.frames = np.empty((size, SCREEN_SIZE, SCREEN_SIZE), np.uint8)
        self.start = np.empty(size, np.int64)
        self.actions = np.empty(size, np.int64)
        self.rewards = np.empty(size, np.float32)
        self.terminal = np.empty(size, np.bool_)
        # terminal 상태(도착 화면) 자체에는 에이전트의 행동이 없다.
        self.valid = np.empty(size, np.bool_)
        self.first = 0
        self.buffer = None
        self.buffer_index = 0

    def _store(self, frame, action, reward, terminal, valid):
        i = self.count % self.size
        self.frames[i] = frame
        self.start[i] = self.first
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminal[i] = terminal
        self.valid[i] = valid
        self.count += 1

    def add(self, state, action, reward, nxt, terminated, truncated=False):
        terminal = terminated or truncated
        self._store(state[-1], action, np.clip(reward, -1, 1), terminal, True)
        if terminal:
            # 마지막 행동의 다음 상태를 남기되 그 상태는 학습 행동 후보에서 제외한다.
            self._store(nxt[-1], 0, 0, False, False)
            self.first = self.count

    def begin_escape(self, state):
        # 마지막 정상 행동의 실제 도착 화면이다. 생명을 잃은 것이 아니므로
        # 직전 행동의 terminal을 바꾸지 않고 이 화면 자체의 샘플링만 막는다.
        self._store(state[-1], 0, 0, False, False)
        self.first = self.count

    def end_escape(self, state):
        # 다음 add가 state[-1]을 저장한다. 앞선 관측만 이력 전용으로 남겨
        # 정책이 실제로 본 네 장을 복원하고 개입 이전과 연결되지 않게 한다.
        for frame in state[:-1]:
            self._store(frame, 0, 0, False, False)

    def _draw(self, batch):
        # 원본처럼 현재와 다음 상태가 모두 기록되어야 한다.
        # 순환 저장에서 덮어쓴 과거 프레임을 참조하는 위치는 제외한다.
        low = max(0, self.count - self.size) + HISTORY_LENGTH
        high = self.count - 1
        if high <= low:
            raise ValueError("Replay Buffer에 유효한 이력이 부족합니다.")
        chosen = []
        while len(chosen) < batch:
            candidates = self.rng.integers(low, high, size=batch - len(chosen))
            chosen.extend(candidates[self.valid[candidates % self.size]].tolist())
        return np.asarray(chosen, dtype=np.int64)

    def _stack(self, indices):
        slots = indices % self.size
        history = indices[:, None] - np.arange(HISTORY_LENGTH - 1, -1, -1)
        start = self.start[slots, None]
        frames = self.frames[np.maximum(history, start) % self.size]
        frames[history < start] = 0
        return frames

    def batch(self, indices, device):
        i = indices % self.size
        states = self._stack(indices)
        following = self._stack(indices + 1)
        return (pixels(states, device), pixels(following, device),
                torch.as_tensor(self.actions[i], device=device),
                torch.as_tensor(self.rewards[i], device=device),
                torch.as_tensor(self.terminal[i], dtype=torch.float32, device=device))

    def sample(self, batch, device):
        # 공식 구현은 512개를 한 번에 추출하고 미니배치 단위로 소비한다.
        if not 1 <= batch <= REPLAY_BUFFER_SIZE:
            raise ValueError("샘플 수는 Replay 샘플 버퍼 크기 이하여야 합니다.")
        if self.buffer is None or self.buffer_index + batch > REPLAY_BUFFER_SIZE:
            self.buffer = self.batch(self._draw(REPLAY_BUFFER_SIZE), device)
            self.buffer_index = 0
        start = self.buffer_index
        self.buffer_index += batch
        return tuple(x[start:self.buffer_index] for x in self.buffer)


def td_values(model, target, batch):
    states, following, actions, rewards, terminal = batch
    q = model(states).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        max_q = target(following).amax(1)
        y = rewards + DISCOUNT * (1 - terminal) * max_q
    return q, y, max_q


def update(model, target, optimizer, batch):
    q, y, _ = td_values(model, target, batch)
    # 원본은 TD error를 [-1, 1]로 제한하고 배치의 gradient를 합산한다.
    # Huber loss(beta=1)의 합에 대한 미분이 이 업데이트와 동일하다.
    loss = nn.functional.smooth_l1_loss(q, y, beta=TD_CLIP, reduction="sum")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach() / q.numel(), q.detach().mean()
