import ale_py
import gymnasium as gym
import numpy as np
import torch
from torch import nn


def device_for(name):
    available = {"cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available(), "cpu": True}
    if name == "auto":
        name = next(key for key, ready in available.items() if ready)
    if not available[name]:
        raise RuntimeError(f"{name} 사용 불가. PyTorch 설치와 장치를 확인하세요.")
    return torch.device(name)


def environment(render=False):
    gym.register_envs(ale_py)
    # 프레임 반복은 전처리 단계에서만 적용한다.
    env = gym.make("ALE/Breakout-v5", frameskip=1, repeat_action_probability=0.0,
                   render_mode="human" if render else None)
    env = gym.wrappers.AtariPreprocessing(env, frame_skip=4, screen_size=84)
    return gym.wrappers.FrameStackObservation(env, stack_size=4)


def movement_actions(action_meanings):
    """좌우 이동 명령에 해당하는 action ID를 반환한다."""
    return {i for i, name in enumerate(action_meanings)
            if "LEFT" in name or "RIGHT" in name}


def network(actions):
    return nn.Sequential(
        nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
        nn.Linear(512, actions),
    )


def pixels(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32) / 255


@torch.no_grad()
def greedy(model, state, device):
    return model(pixels(state[None], device)).argmax(1).item()


class Replay:
    """현재와 다음 화면의 마지막 프레임만 저장하고 샘플링할 때 복원한다."""

    def __init__(self, size):
        self.size = size
        self.count = 0
        self.frames = np.empty((size, 84, 84), np.uint8)
        self.following = np.empty_like(self.frames)
        self.start = np.empty(size, np.int64)
        self.actions = np.empty(size, np.int64)
        self.rewards = np.empty(size, np.float32)
        self.terminal = np.empty(size, np.float32)
        self.first = 0

    def add(self, state, action, reward, nxt, terminated, truncated):
        i = self.count % self.size
        self.frames[i], self.following[i] = state[-1], nxt[-1]
        self.start[i] = self.first
        self.actions[i] = action
        # 호출부에서 계산한 학습 보상을 다시 clipping하지 않고 그대로 보존한다.
        self.rewards[i] = reward
        self.terminal[i] = terminated
        self.count += 1
        if terminated or truncated:
            self.first = self.count

    def sample(self, batch, device):
        # 덮어쓴 프레임이 필요한 가장 오래된 전이 3개는 제외한다.
        low = 0 if self.count <= self.size else self.count - self.size + 3
        t = np.random.randint(low, self.count, batch)
        i = t % self.size
        # 새 에피소드 시작 부분은 최초 화면을 반복한다.
        history = np.maximum(t[:, None] - np.arange(3, -1, -1), self.start[i, None])
        states = self.frames[history % self.size]
        following = np.concatenate((states[:, 1:], self.following[i, None]), axis=1)
        return (pixels(states, device), pixels(following, device),
                *(torch.as_tensor(x[i], device=device)
                  for x in (self.actions, self.rewards, self.terminal)))


def update(model, target, optimizer, batch):
    states, following, actions, rewards, terminal = batch
    q = model(states).gather(1, actions[:, None]).squeeze(1)
    # terminal 전이(생명 1개 학습의 첫 생명 손실 포함)는 미래 보상을 제외한다. 시간 제한만 발생한 경우는 유지한다.
    with torch.no_grad():
        y = rewards + 0.99 * (1 - terminal) * target(following).amax(1)
    loss = nn.functional.smooth_l1_loss(q, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    return loss.detach(), q.detach().mean()
