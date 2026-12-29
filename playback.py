from contextlib import contextmanager, nullcontext
from time import perf_counter, sleep

import numpy as np
import torch

from atari import (ACTION_REPEAT, EVAL_EPSILON, EVAL_MAX_FRAMES, RANDOM_ACTION_REPEAT,
                   environment, network, select_action)


# 약 15초간 무득점이면 다음 행동부터 탐색한다.
STALL_STEPS = 225
DQN_POLICY = "conditional_epsilon_greedy_15s_train_serve"


class WindowClosed(Exception):
    """사용자가 평가 창을 닫았다."""


class FrameQueue:
    """직전 행동의 프레임을 표시하는 동안 다음 행동을 탐색한다."""

    def __init__(self, draw):
        self.draw = draw
        self.frames = []
        self.next_frame = None

    def deadline(self):
        now = perf_counter()
        if self.next_frame is None:
            self.next_frame = now
        # 실제 환경 진행과 화면 갱신에 12ms를 남긴다.
        return self.next_frame + len(self.frames) / 60 - 0.012

    def flush(self):
        for rgb in self.frames:
            if self.next_frame is None:
                self.next_frame = perf_counter()
            sleep(max(0, self.next_frame - perf_counter()))
            if self.draw(rgb) is None:
                raise WindowClosed
            # 짧은 지연은 다음 프레임에서 보정하고 긴 정지는 따라잡지 않는다.
            self.next_frame = max(self.next_frame + 1 / 60, perf_counter() - 0.05)
        self.frames.clear()


@contextmanager
def game_window(env, human, buffered=False):
    """직접 플레이와 AI 관찰에 같은 원본 RGB 화면을 사용한다."""
    import gymnasium as gym
    import pygame

    actions = {name: i for i, name in enumerate(env.env.unwrapped.get_action_meanings())}
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((640, 840))
        controls = "Left / Right | Space: Fire" if human else "Watch"
        pygame.display.set_caption(f"Breakout | {controls} | Esc: Quit")
        clock = pygame.time.Clock()

        def draw(rgb):
            frame = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
            pygame.transform.scale(frame, screen.get_size(), screen)
            pygame.display.flip()
            if not buffered:
                clock.tick(60)
            fire = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key == pygame.K_SPACE:
                        fire = True
            if not human:
                return True
            keys = pygame.key.get_pressed()
            if fire or keys[pygame.K_SPACE]:
                return actions["FIRE"]
            if keys[pygame.K_LEFT] != keys[pygame.K_RIGHT]:
                return actions["LEFT" if keys[pygame.K_LEFT] else "RIGHT"]
            return actions["NOOP"]

        if human:
            yield lambda: draw(env.raw[-1])
        else:
            # 행동 반복 중에도 모든 원본 프레임을 초당 60장으로 표시한다.
            queue = FrameQueue(draw) if buffered else None

            class Viewer(gym.Wrapper):
                def step(self, action):
                    result = self.env.step(action)
                    if buffered:
                        queue.frames.append(result[0].copy())
                    elif draw(result[0]) is None:
                        raise WindowClosed
                    return result

            original = env.env
            env.env = Viewer(original)
            try:
                yield queue
            finally:
                env.env = original
    except WindowClosed:
        pass  # 중단한 게임은 완료 점수에 포함하지 않는다.
    finally:
        pygame.display.quit()


def planned_action(search, env, model, frames, scoreless, rng):
    if scoreless >= STALL_STEPS and rng.random() < EVAL_EPSILON:
        frames.flush()
        return int(rng.integers(env.action_space.n))
    return search(env, model, frames)


def play(model, device, seed, episodes=None, step_budget=None,
         max_frames=EVAL_MAX_FRAMES, render=False, weights=None, human=False,
         actor=None, verbose=True, raw_scores=None, remaining_lives=None, stop=None,
         build_network=network, planner=None):
    """전체 게임 평가. 학습 중 검증은 스텝 예산, 최종 평가는 게임 수로 제한한다."""
    if (episodes is None) == (step_budget is None):
        raise ValueError("episodes 또는 step_budget 중 하나만 지정해야 합니다")
    if planner and (not render or human or actor is not None or weights is None):
        raise ValueError("MCTS requires weighted AI rendering")
    # 화면을 띄우면 ALE와 아래 플레이 루프 양쪽의 프레임 제한을 해제한다.
    if render or human:
        max_frames = None
    scores = []
    repeat = RANDOM_ACTION_REPEAT if model is None and weights is None and actor is None else ACTION_REPEAT
    if human:
        repeat = 1
    rng = np.random.default_rng(seed)
    total_steps = 0
    with (
        environment(action_repeat=repeat, max_frames=max_frames) as env,
        game_window(env, human, buffered=bool(planner)) if render or human else nullcontext() as read_action,
        planner(device, rng) if planner else nullcontext() as search,
    ):
        if weights is not None:
            model = build_network(env.action_space.n)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.to(device).eval()
        dqn = actor is None and model is not None and not human
        while (episodes is None or len(scores) < episodes) and \
                (step_budget is None or total_steps < step_budget):
            state, info = env.reset(seed=seed + len(scores),
                                    random_start=episodes is not None or total_steps > 0)
            score = 0.0
            steps = 0
            scoreless = 0
            while True:
                if stop is not None and stop.requested:
                    return scores
                if human:
                    action = read_action()
                    if action is None:
                        return scores  # 중단한 게임은 평균에서 제외한다.
                elif search is not None:
                    action = planned_action(search, env, model, read_action, scoreless, rng)
                elif actor is not None:
                    action = actor(state)
                else:
                    epsilon = EVAL_EPSILON if scoreless >= STALL_STEPS else 0.0
                    action = select_action(model, state, device, epsilon, rng, env.action_space.n)
                if dqn:
                    state, reward, done, timeout, new_info = env.step(action, match_training_serve=True)
                else:
                    state, reward, done, timeout, new_info = env.step(action)
                score += reward
                steps += 1
                total_steps += 1
                if dqn:
                    if reward > 0 or new_info["lives"] < info["lives"]:
                        scoreless = 0
                    else:
                        scoreless += 1
                info = new_info
                if done or timeout or (max_frames is not None and steps * repeat >= max_frames):
                    if search is not None:
                        read_action.flush()
                    if raw_scores is not None:
                        raw_scores.append(score)
                    if remaining_lives is not None:
                        remaining_lives.append(info["lives"])
                    scores.append(score)
                    if verbose and episodes is not None:
                        print(f"episode={len(scores)} score={score:g} lives={info['lives']}", flush=True)
                    break
                if step_budget is not None and total_steps >= step_budget:
                    # 원본의 주기적 평가처럼 예산 종료 시 미완료 게임은 제외한다.
                    break
    return scores
