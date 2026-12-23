import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import sleep

import numpy as np
import torch

from config import (ACTION_REPEAT, CLEAR_SCORE, EVAL_EPISODES, EVAL_EPSILON, EVAL_MAX_FRAMES,
                    EVAL_SEED, LIFE_LOSS_DELAY_SECONDS, RANDOM_ACTION_REPEAT)
from dqn import life_penalty, device_for, environment, network, select_action


RENDER_NO_SCORE_FRAMES = 2 * 60  # 게임 시간 2초 (초당 60프레임)
RENDER_EXPLORATION_EPSILON = 0.1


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
         policy_epsilon=EVAL_EPSILON, verbose=True, raw_scores=None, remaining_lives=None):
    """전체 게임 평가. 학습 중 검증은 스텝 예산, 최종 평가는 게임 수로 제한한다."""
    if (episodes is None) == (step_budget is None):
        raise ValueError("episodes 또는 step_budget 중 하나만 지정해야 합니다")
    scores = []
    repeat = RANDOM_ACTION_REPEAT if model is None and weights is None else ACTION_REPEAT
    if human:
        repeat = 1
    rng = np.random.default_rng(seed)
    total_steps = 0
    with (
        environment(action_repeat=repeat, max_frames=max_frames) as env,
        game_window(env, human) if render or human else nullcontext() as read_action,
    ):
        if weights is not None:
            model = network(env.action_space.n)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.to(device).eval()
        fire = None if human else env.env.unwrapped.get_action_meanings().index("FIRE")
        render_ai = render and not human and model is not None
        while (episodes is None or len(scores) < episodes) and \
                (step_budget is None or total_steps < step_budget):
            state, info = env.reset(seed=seed + len(scores),
                                    random_start=episodes is not None or total_steps > 0)
            score = penalties = 0.0
            steps = 0
            life_lost = False
            no_score_frames = 0
            while True:
                if human:
                    action = read_action()
                    if action is None:
                        return scores  # 중단한 게임은 평균에서 제외한다.
                elif steps == 0 or life_lost:
                    action = fire
                else:
                    epsilon = policy_epsilon
                    if render_ai:
                        epsilon = (RENDER_EXPLORATION_EPSILON
                                   if no_score_frames >= RENDER_NO_SCORE_FRAMES else 0.0)
                    action = select_action(model, state, device, epsilon, rng, env.action_space.n)
                state, reward, done, timeout, new_info = env.step(action)
                score += reward
                steps += 1
                total_steps += 1
                penalties += life_penalty(info["lives"], new_info["lives"])
                life_lost = new_info["lives"] < info["lives"]
                if render_ai:
                    # 득점하거나 생명을 잃으면 탐색을 끝낸다. 재발사 대기는 세지 않는다.
                    no_score_frames = 0 if reward > 0 or life_lost else no_score_frames + repeat
                info = new_info
                if score >= CLEAR_SCORE or done or timeout or (max_frames is not None and steps * repeat >= max_frames):
                    if raw_scores is not None:
                        raw_scores.append(score)
                    if remaining_lives is not None:
                        remaining_lives.append(info["lives"])
                    scores.append(score + penalties)
                    if verbose and episodes is not None:
                        if render or human:
                            print(f"episode={len(scores)} score={score:g} lives={info['lives']}", flush=True)
                        else:
                            print(f"episode={len(scores)} raw={score:g} lives={info['lives']} "
                                  f"score={scores[-1]:g}", flush=True)
                    break
                if step_budget is not None and total_steps >= step_budget:
                    # 원본의 주기적 평가처럼 예산 종료 시 미완료 게임은 제외한다.
                    break
                if render and life_lost:
                    sleep(LIFE_LOSS_DELAY_SECONDS)
    return scores


def evaluate(weights, device, episodes, seed, render=False, human=False):
    """AI는 화면 관찰 시 무득점 시간이 길어지면 탐색하고 일반 평가 시 논문의 ε-greedy 정책을 사용한다."""
    policy = "human" if human else "random"
    if weights is not None and not human:
        policy = "conditional_epsilon_greedy" if render else "epsilon_greedy"
    print(f"device={device} policy={policy}", flush=True)
    raw_scores = [] if render or human else None
    remaining_lives = [] if render or human else None
    scores = play(None, device, seed, episodes=episodes, render=render, weights=weights,
                  human=human, raw_scores=raw_scores, remaining_lives=remaining_lives)
    if scores:
        if render or human:
            print(f"mean_score={np.mean(raw_scores):.2f} mean_lives={np.mean(remaining_lives):.2f}")
        else:
            print(f"mean={np.mean(scores):.2f}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--human", action="store_true", help="직접 플레이 (← → 이동, Space 발사, Esc 종료)")
    mode.add_argument("--weights", type=Path, help="평가할 가중치 파일")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, help="단독 렌더링은 기본 무작위, 그 외에는 고정 시드")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.human:
        args.render = True
    if args.episodes < 1:
        parser.error("episodes >= 1")
    if args.render:
        print("벽돌 1개당 점수와 공의 속도 변화 (위에서 아래로)\n"
              "  1~2줄  빨강 · 주황    7점    가속 조건\n"
              "    3줄  노랑           4점    가속 조건\n"
              "    4줄  초록           4점    속도 유지\n"
              "  5~6줄  청록 · 파랑    1점    속도 유지\n"
              "상단 3줄의 벽돌을 맞히거나 패들로 공을 연속 12회 받으면 공이 빨라집니다.", flush=True)
    if args.seed is None:
        if args.render:
            args.seed = int(np.random.default_rng().integers(0, 2**31))
            print(f"seed={args.seed}")
        else:
            args.seed = EVAL_SEED
    device = torch.device("cpu") if args.human else device_for(args.device)
    evaluate(args.weights, device, args.episodes, args.seed, args.render, human=args.human)
