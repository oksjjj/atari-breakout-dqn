import argparse
import csv
import re
from datetime import datetime
from pathlib import Path
from time import sleep

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dqn import device_for, environment, greedy, network


LIFE_LOSS_DELAY_SECONDS = 1.0


def evaluate(weights, device, episodes, seed, render=False):
    """저장된 가중치 또는 무작위 정책으로 평가하고 에피소드별 점수를 반환한다."""
    scores = []
    with environment(render) as env:
        env.action_space.seed(seed)
        model = None
        if weights:
            model = network(env.action_space.n)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.to(device).eval()
        print(f"device={device} policy={'greedy' if model else 'random'}")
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
                if done or timeout:
                    break
                # 화면을 관찰할 때만 남은 생명으로 공을 다시 발사하기 전에 잠시 멈춘다.
                # 환경의 스텝을 진행하지 않으므로 게임 상태와 평가 점수는 그대로 유지된다.
                if render and launch:
                    sleep(LIFE_LOSS_DELAY_SECONDS)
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


def evaluate_checkpoints(checkpoint_dir, device, episodes, seed, render=False):
    """스텝별 가중치를 동일한 조건으로 평가하고 CSV와 TensorBoard에 기록한다."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = list_checkpoints(checkpoint_dir)
    # 평가를 반복해도 기존 평가 결과를 덮어쓰지 않는다.
    output = checkpoint_dir.parent / "evaluation" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    csv_path = output / "checkpoint_scores.csv"
    fields = ["step", "weights", "seed", "episodes", "mean_score",
              "std_score", "min_score", "max_score"]
    with csv_path.open("w", encoding="utf-8", newline="") as file, \
            SummaryWriter(str(output)) as writer:
        rows = csv.DictWriter(file, fieldnames=fields)
        rows.writeheader()
        writer.add_text("config", str({"seed": seed, "episodes": episodes,
                                       "device": str(device)}))

        for step, weights in checkpoints:
            print(f"step={step} weights={weights}", flush=True)
            scores = evaluate(weights, device, episodes, seed, render)
            # 에피소드별 원점수의 평균과 분산 정도, 최솟값과 최댓값을 비교한다.
            metrics = {"mean_score": float(np.mean(scores)),
                       "std_score": float(np.std(scores)),
                       "min_score": float(np.min(scores)),
                       "max_score": float(np.max(scores))}
            rows.writerow({"step": step, "weights": str(weights), "seed": seed,
                           "episodes": episodes, **metrics})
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
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes >= 1")
    device = device_for(args.device)
    if args.checkpoints is not None:
        try:
            evaluate_checkpoints(args.checkpoints, device, args.episodes, args.seed, args.render)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        evaluate(args.weights, device, args.episodes, args.seed, args.render)
