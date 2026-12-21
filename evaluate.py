import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dqn import device_for, environment, greedy, network


def evaluate(weights, device, episodes, seed, render=False, single_life=None):
    """저장된 가중치 또는 무작위 정책으로 평가하고 에피소드별 점수를 반환한다."""
    # 화면 관찰은 첫 생명까지만, 화면 없는 성능 평가는 전체 게임이 기본이다.
    if single_life is None:
        single_life = render
    mode = "single_life" if single_life else "full_game"
    scores = []
    with environment(render) as env:
        env.action_space.seed(seed)
        model = None
        if weights:
            model = network(env.action_space.n)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.to(device).eval()
        print(f"device={device} policy={'greedy' if model else 'random'} mode={mode}")
        fire = env.unwrapped.get_action_meanings().index("FIRE")
        for episode in range(episodes):
            # 모든 가중치를 동일한 seed의 에피소드로 평가한다.
            state, info = env.reset(seed=seed + episode)
            launch = True
            score = 0
            while True:
                if launch:
                    action = fire
                elif model is None:
                    action = env.action_space.sample()
                else:
                    action = greedy(model, state, device)
                state, reward, done, timeout, new_info = env.step(action)
                score += reward
                launch = new_info["lives"] < info["lives"]
                info = new_info
                # 생명 1개 평가에서는 공을 놓친 시점의 점수까지 계산하고 종료한다.
                # 전체 게임 평가에서는 남은 생명이 있으면 다음 스텝에 FIRE를 실행한다.
                if done or timeout or (single_life and launch):
                    break
            print(f"episode={episode + 1} score={score}")
            scores.append(score)
    print(f"mean={np.mean(scores):.2f}")
    return scores


def list_checkpoints(checkpoint_dir):
    """파일명에서 학습 스텝을 추출하고 스텝이 작은 가중치부터 정렬한다."""
    checkpoint_dir = Path(checkpoint_dir)
    paths = []
    for path in checkpoint_dir.glob("step_*.pt"):
        match = re.fullmatch(r"step_(\d+)\.pt", path.name)
        if match and path.is_file():
            paths.append((int(match.group(1)), path))
    if not paths:
        raise ValueError(f"스텝별 가중치를 찾을 수 없습니다: {checkpoint_dir}")
    if len({step for step, _ in paths}) != len(paths):
        raise ValueError(f"동일한 스텝의 가중치가 여러 개 있습니다: {checkpoint_dir}")
    return sorted(paths)


def evaluate_checkpoints(checkpoint_dir, device, episodes, seed, render=False, single_life=None):
    """스텝별 가중치를 동일한 조건으로 평가하고 CSV와 TensorBoard에 기록한다."""
    if single_life is None:
        single_life = render
    mode = "single_life" if single_life else "full_game"
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = list_checkpoints(checkpoint_dir)
    # 평가를 반복해도 기존 평가 결과를 덮어쓰지 않는다.
    # 생명 1개 점수와 전체 게임 점수를 서로 다른 경로에 저장한다.
    output = (checkpoint_dir.parent / "evaluation" / mode
              / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    output.mkdir(parents=True)
    csv_path = output / "checkpoint_scores.csv"
    fields = ["step", "weights", "seed", "episodes", "evaluation_mode", "mean_score",
              "std_score", "min_score", "max_score"]
    with csv_path.open("w", encoding="utf-8", newline="") as file, \
            SummaryWriter(str(output)) as writer:
        rows = csv.DictWriter(file, fieldnames=fields)
        rows.writeheader()
        writer.add_text("config", str({"seed": seed, "episodes": episodes,
                                       "device": str(device), "evaluation_mode": mode}))

        for step, weights in checkpoints:
            print(f"step={step} weights={weights}", flush=True)
            scores = evaluate(weights, device, episodes, seed, render, single_life)
            # 에피소드별 원점수의 평균과 분산 정도, 최솟값과 최댓값을 비교한다.
            metrics = {"mean_score": float(np.mean(scores)),
                       "std_score": float(np.std(scores)),
                       "min_score": float(np.min(scores)),
                       "max_score": float(np.max(scores))}
            rows.writerow({"step": step, "weights": str(weights), "seed": seed,
                           "episodes": episodes, "evaluation_mode": mode, **metrics})
            for name, value in metrics.items():
                writer.add_scalar(f"eval/{name}", value, step)
            # 평가가 중간에 중단되어도 완료된 스텝의 결과는 남긴다.
            file.flush()
            writer.flush()

    print(f"평가 결과 CSV: {csv_path}")
    print(f"TensorBoard 로그: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", type=Path, help="평가할 가중치 파일")
    mode.add_argument("--checkpoints", type=Path, help="일괄 평가할 스텝별 가중치 디렉터리")
    parser.add_argument("--render", action="store_true")
    life_mode = parser.add_mutually_exclusive_group()
    life_mode.add_argument("--single-life", dest="single_life", action="store_true",
                           help="첫 번째 생명을 잃으면 해당 에피소드 종료")
    life_mode.add_argument("--full-game", dest="single_life", action="store_false",
                           help="모든 생명을 잃거나 게임이 종료될 때까지 평가")
    parser.set_defaults(single_life=None)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes >= 1")
    device = device_for(args.device)
    if args.checkpoints is not None:
        try:
            evaluate_checkpoints(args.checkpoints, device, args.episodes, args.seed,
                                 args.render, args.single_life)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        evaluate(args.weights, device, args.episodes, args.seed, args.render, args.single_life)
