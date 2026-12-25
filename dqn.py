from collections import deque

import ale_py
import cv2
import gymnasium as gym
import numpy as np
import torch
from torch import nn

from config import (
    ACTION_REPEAT, DISCOUNT, EPSILON_DECAY_STEPS, EPSILON_END,
    HISTORY_LENGTH, MAX_NOOPS, REPLAY_BUFFER_SIZE, SCREEN_SIZE, TD_CLIP,
)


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


def device_for(name):
    available = {"cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available(), "cpu": True}
    if name == "auto":
        name = next(key for key, ready in available.items() if ready)
    if not available[name]:
        raise RuntimeError(f"{name} 사용 불가. PyTorch 설치와 장치를 확인하세요.")
    return torch.device(name)


def preprocess(rgb):
    """RGB max pooling 이후 휘도 영상으로 변환하고 84 × 84로 축소한다."""
    gray = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (SCREEN_SIZE, SCREEN_SIZE),
                      interpolation=cv2.INTER_LINEAR).clip(0, 255).astype(np.uint8)


class DQNEnvironment:
    """원본 코드의 action repeat, RGB pooling, NOOP 시작 및 생명 경계를 처리한다."""

    def __init__(self, env, training=False, action_repeat=ACTION_REPEAT):
        self.env = env
        self.action_space = env.action_space
        self.training = training
        self.action_repeat = action_repeat
        self.noop = env.unwrapped.get_action_meanings().index("NOOP")
        self.rng = np.random.default_rng()
        self.raw = deque(maxlen=2)
        self.history = deque(maxlen=HISTORY_LENGTH)
        self.info = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.env.close()

    def _observation(self):
        pooled = np.maximum(self.raw[0], self.raw[-1])
        self.history.append(preprocess(pooled))
        return np.stack(self.history)

    def _new_history(self):
        # 이전 생명 또는 게임의 영상이 새 학습 상태에 포함되지 않도록 0으로 채운다.
        self.history.clear()
        self.history.extend(np.zeros((SCREEN_SIZE, SCREEN_SIZE), dtype=np.uint8)
                            for _ in range(HISTORY_LENGTH - 1))

    def _noops(self, random_start):
        """평가 시작 시 총 1~30회, 학습 구간은 공개 구현의 초기 관측 1회를 포함한다."""
        self.raw.clear()
        self._new_history()
        count = 1
        if random_start:
            count = int(self.rng.integers(1, MAX_NOOPS + 1)) + int(self.training)
        for _ in range(count):
            frame, _, done, timeout, info = self.env.step(self.noop)
            self.raw.append(frame.copy())
            self.info = info
            if done or timeout:
                # NOOP 중 실제 게임이 종료되면 새 게임에서 다시 시작한다.
                return self.reset()
        return self._observation(), self.info

    def reset(self, seed=None, random_start=True):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        _, self.info = self.env.reset(seed=seed)
        return self._noops(random_start)

    def resume(self):
        """학습상 terminal이 발생해도 남은 생명과 벽돌은 유지한다."""
        return self._noops(random_start=True)

    def step(self, action):
        reward_sum = 0.0
        previous_lives = self.info["lives"]
        for _ in range(self.action_repeat):
            frame, reward, done, timeout, info = self.env.step(action)
            self.raw.append(frame.copy())
            reward_sum += reward
            self.info = info
            # 학습할 때는 생명을 잃은 프레임에서 즉시 반복 행동을 중단한다.
            if done or timeout or (self.training and info["lives"] < previous_lives):
                break
        return self._observation(), reward_sum, done, timeout, info


def environment(render=False, training=False, action_repeat=ACTION_REPEAT, max_frames=None):
    gym.register_envs(ale_py)
    # 프레임 반복을 직접 처리하여 생명 손실 순간 중단할 수 있게 한다.
    # 0은 ALE의 자체 게임 시간 제한을 비활성화한다.
    env = gym.make("ALE/Breakout-v5", obs_type="rgb", frameskip=1,
                   repeat_action_probability=0.0, full_action_space=False,
                   max_num_frames_per_episode=0 if max_frames is None else max_frames,
                   render_mode="human" if render else None)
    return DQNEnvironment(env, training, action_repeat)


def network(actions):
    # 첫 합성곱의 padding=1은 공식 Lua 네트워크 설정을 따른다.
    return nn.Sequential(
        nn.Conv2d(HISTORY_LENGTH, 32, 8, 4, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
        nn.Linear(512, actions),
    )


def pixels(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32) / 255


@torch.no_grad()
def greedy(model, state, device, rng):
    q = model(pixels(state[None], device))[0].cpu().numpy()
    # Q값이 같으면 첫 번째 행동으로 고정하지 않고 균등하게 선택한다.
    return int(rng.choice(np.flatnonzero(q == q.max())))


def select_action(model, state, device, epsilon, rng, actions):
    if model is None or rng.random() < epsilon:
        return int(rng.integers(actions))
    return greedy(model, state, device, rng)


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
