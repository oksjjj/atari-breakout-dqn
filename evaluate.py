import argparse
from pathlib import Path

import numpy as np
import torch

from atari import EVAL_EPISODES, EVAL_SEED, device_for, network
from playback import DQN_POLICY, play


def evaluate(weights, device, episodes, seed, render=False, human=False, *, escape_log=False, build_network=network):
    """화면 표시 여부와 관계없이 동일한 평가 정책을 사용한다."""
    policy = "human" if human else "random"
    if weights is not None and not human:
        policy = DQN_POLICY
    print(f"device={device} policy={policy}", flush=True)
    raw_scores = [] if render or human else None
    remaining_lives = [] if render or human else None
    scores = play(None, device, seed, episodes=episodes, render=render, weights=weights, escape_log=escape_log,
                  build_network=build_network,
                  human=human, raw_scores=raw_scores, remaining_lives=remaining_lives)
    if weights is not None and not render and not human:
        mean = f"{np.mean(scores):.2f}" if scores else "N/A"
        print(f"mean={mean} n={len(scores)} skipped={scores.skipped}")
    elif scores:
        if render or human:
            print(f"mean_score={np.mean(raw_scores):.2f} mean_lives={np.mean(remaining_lives):.2f}")
        else:
            print(f"mean={np.mean(scores):.2f}")
    return scores


def main(*, build_network=network):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--human", action="store_true", help="직접 플레이 (← → 이동, Space 발사, Esc 종료)")
    mode.add_argument("--weights", type=Path, help="평가할 가중치 파일")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--escape-log", action="store_true", help="렌더링 중 [ESCAPE] 진단 로그 출력")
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
    evaluate(args.weights, device, args.episodes, args.seed, args.render, human=args.human, escape_log=args.escape_log,
             build_network=build_network)


if __name__ == "__main__":
    main()
