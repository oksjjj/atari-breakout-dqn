"""렌더링 전용 UCT 탐색. 실제 게임에는 루트에서 선택한 행동만 적용한다."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import log, sqrt

import torch

from atari import environment, pixels


@dataclass
class Node:
    snapshot: tuple | None
    reward: float = 0.0
    visits: int = 0
    total: float = 0.0
    bootstrap: float = 0.0
    children: dict = field(default_factory=dict)


def capture(env):
    # 프레임 배열은 step에서 새로 생성되므로 큐의 내용만 보존하면 된다.
    return (env.env.unwrapped.ale.cloneSystemState(), tuple(env.raw),
            tuple(env.history), env.info.copy(), env.episode_score)


def restore(sim, snapshot):
    state, raw, history, info, score = snapshot
    sim.env.unwrapped.ale.restoreSystemState(state)
    sim.raw.clear()
    sim.raw.extend(raw)
    sim.history.clear()
    sim.history.extend(history)
    sim.info = info.copy()
    sim.episode_score = score


@torch.no_grad()
def choose(env, sim, model, device, rng, simulations=32, depth=16, deadline=None):
    root = Node(capture(env))
    actions = range(env.action_space.n)
    for _ in range(simulations):
        # 모든 루트 행동을 한 번씩 비교한 뒤 남은 시간만큼 UCT를 확장한다.
        if deadline is not None and root.visits >= len(actions) and perf_counter() >= deadline:
            break
        node = root
        path = []
        value = 0.0
        for level in range(depth):
            missing = [a for a in actions if a not in node.children]
            if missing:
                action = int(rng.choice(missing))
                restore(sim, node.snapshot)
                lives = sim.info["lives"]
                state, reward, done, timeout, info = sim.step(action)
                terminal = done or timeout or info["lives"] < lives
                child = Node(None if terminal else capture(sim), min(1.0, max(-1.0, reward)))
                node.children[action] = child
                if not terminal:
                    child.bootstrap = model(pixels(state[None], device)).max().item()
            else:
                # 각 자식의 평균 할인 수익과 방문 횟수로 UCT를 계산한다.
                bonus = 2 * log(node.visits)
                child = max(node.children.values(),
                            key=lambda c: c.total / c.visits + sqrt(bonus / c.visits))
            path.append(child)
            if child.snapshot is None:
                break
            if missing or level + 1 == depth:
                value = child.bootstrap
                break
            node = child

        root.visits += 1
        for child in reversed(path):
            value = child.reward + 0.99 * value
            child.total += value
            child.visits += 1

    return max(root.children, key=lambda a: (root.children[a].visits, root.children[a].total))


@contextmanager
def search_policy(device, rng):
    # training=True는 생명 손실 시 자동 재발사를 막는다. 가중치 갱신은 없다.
    with environment(training=True) as sim, ThreadPoolExecutor(max_workers=1) as worker:
        sim.reset(seed=0)

        def search(env, model, frames):
            # 메인 스레드는 표시만 담당하며, 탐색이 끝날 때까지 원본 ALE를 진행하지 않는다.
            result = worker.submit(choose, env, sim, model, device, rng,
                                   deadline=frames.deadline())
            frames.flush()
            return result.result()

        yield search
