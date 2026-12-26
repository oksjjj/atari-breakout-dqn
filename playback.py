from contextlib import contextmanager, nullcontext

import numpy as np
import torch

from atari import (ACTION_REPEAT, EVAL_MAX_FRAMES, RANDOM_ACTION_REPEAT,
                   environment, network, pixels, select_action)


DQN_POLICY = "greedy_loop_ranked_v1"


class BallLoop:
    """패들로 내려오는 공이 같은 경로를 두 주기 연속 이동했는지 확인한다."""

    def __init__(self):
        self.path = []
        self.crossings = []
        self.pending = None
        self.attempts = {}

    def next_rank(self):
        """반복 확인 직후 한 번만 개입한다. None은 순위를 소진한 경로다."""
        if self.pending is None:
            return 1
        key = self.pending
        self.pending = None
        self.path.clear()
        self.crossings.clear()
        rank = self.attempts.get(key, 2)
        if rank > 3:
            return None
        self.attempts[key] = rank + 1
        return rank

    def observe(self, x, y):
        # RAM y=165는 화면 y=174 부근이다. 패들에 닿기 전에 행동을 바꾼다.
        crossing = bool(self.path) and self.path[-1][1] < 165 <= y
        self.path.append((x, y))
        if not crossing:
            return
        end = len(self.path) - 1
        self.crossings.append(end)
        # 한 번의 왕복뿐 아니라 여러 번 반사된 뒤 돌아오는 긴 주기도 비교한다.
        for n in range(1, (len(self.crossings) - 1) // 2 + 1):
            start = self.crossings[-2*n-1]
            mid = self.crossings[-n-1]
            if mid - start != end - mid or self.path[start] != (x, y):
                continue
            if self.path[start:mid+1] == self.path[mid:end+1]:
                # 여러 왕복으로 구성된 A-B와 B-A는 같은 주기로 기억한다.
                cuts = self.crossings[-n-1:]
                parts = tuple(bytes(v for point in self.path[i:j] for v in point)
                              for i, j in zip(cuts, cuts[1:]))
                self.pending = min(parts[k:] + parts[:k] for k in range(n))
                break


@torch.no_grad()
def ranked_action(model, state, device, rank):
    q = model(pixels(state[None], device))[0].cpu().numpy()
    # 동점이면 행동 번호가 작은 순서로 정렬한다.
    return int(np.argsort(-q, kind="stable")[rank - 1])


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
         actor=None, verbose=True, raw_scores=None, remaining_lives=None, stop=None):
    """전체 게임 평가. 학습 중 검증은 스텝 예산, 최종 평가는 게임 수로 제한한다."""
    if (episodes is None) == (step_budget is None):
        raise ValueError("episodes 또는 step_budget 중 하나만 지정해야 합니다")
    scores = []
    repeat = RANDOM_ACTION_REPEAT if model is None and weights is None and actor is None else ACTION_REPEAT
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
        while (episodes is None or len(scores) < episodes) and \
                (step_budget is None or total_steps < step_budget):
            state, info = env.reset(seed=seed + len(scores),
                                    random_start=episodes is not None or total_steps > 0)
            score = 0.0
            steps = 0
            loop = BallLoop() if model is not None and actor is None and not human else None
            while True:
                if stop is not None and stop.requested:
                    return scores
                if human:
                    action = read_action()
                    if action is None:
                        return scores  # 중단한 게임은 평균에서 제외한다.
                elif actor is not None:
                    action = actor(state)
                elif loop is not None:
                    rank = loop.next_rank()
                    if rank is None:
                        action = select_action(model, state, device, 0.1, rng, env.action_space.n)
                    else:
                        action = ranked_action(model, state, device, rank)
                else:
                    action = select_action(None, state, device, 0.0, rng, env.action_space.n)
                if loop is None:
                    state, reward, done, timeout, new_info = env.step(action)
                else:
                    state, reward, done, timeout, new_info = env.step(action, track_ball=loop.observe)
                    if reward > 0 or new_info["lives"] < info["lives"]:
                        loop = BallLoop()
                score += reward
                steps += 1
                total_steps += 1
                info = new_info
                if done or timeout or (max_frames is not None and steps * repeat >= max_frames):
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
