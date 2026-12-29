from collections import deque

import ale_py
import cv2
import gymnasium as gym
import numpy as np
import torch
from torch import nn

CLEAR_SCORE = 864
SCREEN_SIZE = 84
HISTORY_LENGTH = 4
ACTION_REPEAT = 4
RANDOM_ACTION_REPEAT = 6
MAX_NOOPS = 30
EVAL_EPSILON = 0.1
EVAL_EPISODES = 30
EVAL_MAX_FRAMES = 18_000
EVAL_SEED = 1000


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


class AtariEnvironment:
    """원본 코드의 action repeat, RGB pooling, NOOP 시작 및 생명 경계를 처리한다."""

    def __init__(self, env, training=False, action_repeat=ACTION_REPEAT):
        self.env = env
        self.action_space = env.action_space
        self.training = training
        self.action_repeat = action_repeat
        meanings = env.unwrapped.get_action_meanings()
        self.noop = meanings.index("NOOP")
        self.fire = meanings.index("FIRE")
        self.rng = np.random.default_rng()
        self.raw = deque(maxlen=2)
        self.history = deque(maxlen=HISTORY_LENGTH)
        self.info = None
        self.episode_score = 0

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

    def _serve_actions(self, random_start, *, after_loss=False):
        """평가 시작 시 총 1~30회, 학습 구간은 공개 구현의 초기 관측 1회를 포함한다."""
        self.raw.clear()
        self._new_history()
        count = 1
        if random_start:
            count = int(self.rng.integers(1, MAX_NOOPS + 1)) + int(self.training or after_loss)
        # 발사까지 환경 초기화로 처리해 DQN이 실제로 선택한 행동만 학습한다.
        return [self.noop] * count + [self.fire]

    def _serve(self, random_start):
        for action in self._serve_actions(random_start):
            frame, _, done, timeout, info = self.env.step(action)
            self.raw.append(frame.copy())
            self.info = info
            if done or timeout:
                # 발사 준비 중 실제 게임이 종료되면 새 게임에서 다시 시작한다.
                return self.reset()
        return self._observation(), self.info

    def reset(self, seed=None, random_start=True):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.episode_score = 0
        _, self.info = self.env.reset(seed=seed)
        return self._serve(random_start)

    def resume(self):
        """학습상 terminal이 발생해도 남은 생명과 벽돌은 유지한다."""
        return self._serve(random_start=True)

    def _advance(self, action):
        frame, reward, done, timeout, info = self.env.step(action)
        self.raw.append(frame.copy())
        self.info = info
        # 두 번째 벽을 모두 깨면 남은 생명과 무관하게 해당 프레임에서 종료한다.
        # 학습용 보상 클리핑 전에 게임 원점수를 누적하며 생명 손실 시에도 유지한다.
        self.episode_score += reward
        return reward, done or self.episode_score >= CLEAR_SCORE, timeout, info

    def step(self, action, *, match_training_serve=False, frame_control=None):
        reward_sum = 0.0
        previous_lives = self.info["lives"]
        for _ in range(self.action_repeat):
            # 탈출 중에는 매 프레임 패들을 제어한다.
            move = frame_control.choose(self, action) if frame_control is not None else action
            reward, done, timeout, info = self._advance(move)
            reward_sum += reward
            if done or timeout:
                break
            if info["lives"] < previous_lives:
                # 학습은 별도 resume()을 호출한다. DQN 평가도 같은 초기화와 발사 순서를 쓴다.
                if not self.training and info["lives"] > 0:
                    actions = (self._serve_actions(True, after_loss=True)
                               if match_training_serve else [self.fire])
                    for serve_action in actions:
                        reward, done, timeout, info = self._advance(serve_action)
                        reward_sum += reward
                        # 평가 시간 제한에 도달하면 새 게임으로 넘어가지 않는다.
                        if done or timeout:
                            break
                break
            # 탈출 득점 직후 관측을 반환해 다음 프레임부터 새 Greedy 행동을 적용한다.
            if frame_control is not None and reward > 0:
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
    return AtariEnvironment(env, training, action_repeat)


def network(actions, *, channels=(64, 128, 128)):
    c1, c2, c3 = channels
    # 첫 합성곱의 padding=1은 공식 Lua 네트워크 설정을 따른다.
    return nn.Sequential(
        nn.Conv2d(HISTORY_LENGTH, c1, 8, 4, padding=1), nn.ReLU(),
        nn.Conv2d(c1, c2, 4, 2), nn.ReLU(),
        nn.Conv2d(c2, c3, 3, 1), nn.ReLU(),
        nn.Flatten(), nn.Linear(c3 * 7 * 7, 512), nn.ReLU(),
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
