from contextlib import ExitStack, contextmanager, nullcontext

import numpy as np
import torch

from atari import (ACTION_REPEAT, EVAL_MAX_FRAMES, RANDOM_ACTION_REPEAT,
                   environment, network, select_action)
from paddle_escape import LOOKAHEAD, PaddleEscape
from endgame import STALL_LIMIT, STALL_STEPS, game_status, stall_epsilon


DQN_POLICY = "random_rebound_16f_6s_eps120_180_240_reset300_train_serve"


class WindowClosed(Exception):
    """사용자가 평가 창을 닫았다."""


@contextmanager
def game_window(env, human):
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
            class Viewer(gym.Wrapper):
                def step(self, action):
                    result = self.env.step(action)
                    if draw(result[0]) is None:
                        raise WindowClosed
                    return result

            original = env.env
            env.env = Viewer(original)
            try:
                yield None
            finally:
                env.env = original
    except WindowClosed:
        pass  # 중단한 게임은 완료 점수에 포함하지 않는다.
    finally:
        pygame.display.quit()


def play(model, device, seed, episodes=None, step_budget=None,
         max_frames=EVAL_MAX_FRAMES, render=False, weights=None, human=False,
         actor=None, verbose=True, raw_scores=None, remaining_lives=None, stop=None,
         build_network=network, progress_label=None, escape_log=False):
    """전체 게임 평가. 학습 중 검증은 스텝 예산, 최종 평가는 게임 수로 제한한다."""
    if (episodes is None) == (step_budget is None):
        raise ValueError("episodes 또는 step_budget 중 하나만 지정해야 합니다")
    # 화면을 띄우면 ALE와 아래 플레이 루프 양쪽의 프레임 제한을 해제한다.
    if render or human:
        max_frames = None
    scores = []
    repeat = RANDOM_ACTION_REPEAT if model is None and weights is None and actor is None else ACTION_REPEAT
    if human:
        repeat = 1
    rng = np.random.default_rng(seed)
    total_steps = attempts = 0
    simulator = None
    milestones = {}
    if progress_label and step_budget:
        print(f"{progress_label} | started | budget={step_budget:,}", flush=True)
        # 게임이 끝나지 않아도 진행률을 표시한다. 최종 결과는 호출자가 출력한다.
        for percent in (20, 40, 60, 80):
            at = (step_budget * percent + 99) // 100
            if at < step_budget:
                milestones[at] = percent
    with (
        ExitStack() as resources,
        environment(action_repeat=repeat, max_frames=max_frames) as env,
        game_window(env, human) if render or human else nullcontext() as read_action,
    ):
        if weights is not None:
            model = build_network(env.action_space.n)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.to(device).eval()
        dqn = actor is None and model is not None and not human
        while (episodes is None or attempts < episodes) and \
                (step_budget is None or total_steps < step_budget):
            state, info = env.reset(seed=seed + attempts,
                                    random_start=episodes is not None or total_steps > 0)
            attempts += 1
            score = 0.0
            steps = 0
            scoreless = 0
            escape = None
            while True:
                if stop is not None and stop.requested:
                    return scores
                if human:
                    action = read_action()
                    if action is None:
                        return scores  # 중단한 게임은 평균에서 제외한다.
                elif actor is not None:
                    action = actor(state)
                else:
                    epsilon = stall_epsilon(scoreless) if dqn and not render else 0.0
                    action = select_action(model, state, device, epsilon, rng, env.action_space.n)
                    if epsilon:
                        escape = None
                    elif dqn and scoreless >= STALL_STEPS:
                        if simulator is None:
                            simulator = resources.enter_context(environment())
                            simulator.reset(seed=0)
                        if escape is None:
                            escape = PaddleEscape(simulator, rng, diagnostics=render and escape_log,
                                                  fast_render=render)
                            if render and escape_log:
                                print(f"[ESCAPE] active | lookahead={LOOKAHEAD}", flush=True)
                if dqn:
                    state, reward, done, timeout, new_info = env.step(
                        action, match_training_serve=True, frame_control=escape)
                else:
                    state, reward, done, timeout, new_info = env.step(action)
                score += reward
                steps += 1
                total_steps += 1
                if dqn:
                    if reward > 0 or new_info["lives"] < info["lives"]:
                        scoreless = 0
                        escape = None
                    else:
                        scoreless += 1
                info = new_info
                finished = done or timeout or (max_frames is not None and steps * repeat >= max_frames)
                stalled = dqn and not render and not done and scoreless >= STALL_LIMIT
                if stalled:
                    print(f"[STALL] eval seed={seed + attempts - 1} | {game_status(env, scoreless)} | skipped",
                          flush=True)
                    finished = True
                elif finished:
                    if raw_scores is not None:
                        raw_scores.append(score)
                    if remaining_lives is not None:
                        remaining_lives.append(info["lives"])
                    scores.append(score)
                    if verbose and episodes is not None:
                        print(f"episode={len(scores)} score={score:g} lives={info['lives']}", flush=True)
                if total_steps in milestones:
                    mean = f"{np.mean(scores):.2f}" if scores else "N/A"
                    if dqn and not finished:
                        print(f"[GAME]  {game_status(env, scoreless)}", flush=True)
                    print(f"{progress_label} | {milestones[total_steps]:3d}% | "
                          f"eval_mean={mean} n={len(scores)}", flush=True)
                if finished:
                    break
                if step_budget is not None and total_steps >= step_budget:
                    # 원본의 주기적 평가처럼 예산 종료 시 미완료 게임은 제외한다.
                    break
    return scores
