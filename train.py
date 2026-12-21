import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dqn import Replay, device_for, environment, greedy, movement_actions, network, update


DEFAULT_SAVE_INTERVAL = 100_000
DEFAULT_MOVEMENT_PENALTY = 0.005
DEFAULT_MOVEMENT_PENALTY_START = 1_000_000
DEFAULT_MOVEMENT_PENALTY_RAMP_STEPS = 1_000_000


def movement_penalty_at(step, max_penalty, start_step, ramp_steps):
    """공을 받는 행동을 먼저 학습하도록 초기에는 이동 비용을 부과하지 않는다."""
    if step <= start_step:
        return 0.0
    # 이후 지정한 기간에 걸쳐 최대 이동 비용까지 선형으로 증가시킨다.
    # 증가 기간이 0이면 시작 시점 이후 곧바로 최대 비용을 적용한다.
    if ramp_steps == 0:
        return max_penalty
    return max_penalty * min((step - start_step) / ramp_steps, 1.0)


def learning_reward(score_reward, moved, movement_penalty):
    """원래 DQN의 reward clipping 이후 좌우 이동 비용을 차감한다."""
    return float(np.sign(score_reward)) - movement_penalty * moved


def save_weights(model, run, step):
    """스텝별 가중치를 보존하고 latest.pt에는 가장 최근 가중치를 저장한다."""
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoints / f"step_{step:08d}.pt"

    # CPU 가중치로 저장하여 다른 장치에서도 읽을 수 있게 한다.
    # 파일을 완전히 쓴 뒤 이름을 바꿔 평가 도중 미완성 파일을 읽지 않도록 한다.
    tmp = checkpoint.with_suffix(".tmp")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, tmp)
    tmp.replace(checkpoint)

    latest = run / "latest.pt"
    tmp_latest = latest.with_suffix(".tmp")
    copyfile(checkpoint, tmp_latest)
    tmp_latest.replace(latest)
    return checkpoint


def train(args):
    device = device_for(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    mode = "single_life" if args.single_life else "full_game"
    print(f"device={device} run={run} mode={mode} "
          f"movement_penalty_max={args.movement_penalty} "
          f"penalty_start={args.movement_penalty_start} "
          f"penalty_ramp_steps={args.movement_penalty_ramp_steps}", flush=True)
    env = environment()
    env.action_space.seed(args.seed)
    model = network(env.action_space.n)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.to(device)
    target = deepcopy(model).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    replay = Replay(args.capacity)
    scores = deque(maxlen=100)
    state, info = env.reset(seed=args.seed)
    action_meanings = env.unwrapped.get_action_meanings()
    fire = action_meanings.index("FIRE")
    move_actions = movement_actions(action_meanings)
    launch = True
    score = length = moves = 0
    episode_learning_reward = 0.0
    start = monotonic()
    with SummaryWriter(str(run)) as writer:
        writer.add_text("config", str(vars(args)))
        for step in range(1, args.steps + 1):
            epsilon = max(0.1, 1 - 0.9 * max(0, step - args.warmup) / 1_000_000)
            if launch:
                action = fire
            elif np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = greedy(model, state, device)
            nxt, reward, done, timeout, new_info = env.step(action)
            life_lost = new_info["lives"] < info["lives"]
            # 생명 1개 학습: 첫 생명 손실을 terminal로 저장하여 이후 보상을 TD 목표에 더하지 않는다.
            # 전체 게임 학습: 환경에서 실제로 게임 종료를 알렸을 때만 terminal로 저장한다.
            terminal = done or (args.single_life and life_lost)
            # 실제 게임 점수는 유지하고, 가중치 업데이트에만 이동 비용을 반영한다.
            moved = action in move_actions
            current_penalty = movement_penalty_at(
                step, args.movement_penalty, args.movement_penalty_start,
                args.movement_penalty_ramp_steps,
            )
            train_reward = learning_reward(reward, moved, current_penalty)
            replay.add(state, action, train_reward, nxt, terminal, timeout)
            launch = life_lost
            state, info = nxt, new_info
            score += reward
            episode_learning_reward += train_reward
            moves += int(moved)
            length += 1
            if terminal or timeout:
                # 에피소드가 끝나면 남은 생명이나 벽돌 상태를 이어가지 않고 새 게임을 시작한다.
                scores.append(score)
                writer.add_scalar("episode/score", score, step)
                writer.add_scalar("episode/mean100", np.mean(scores), step)
                writer.add_scalar("episode/length", length, step)
                writer.add_scalar("episode/moves", moves, step)
                writer.add_scalar("episode/move_ratio", moves / length, step)
                writer.add_scalar("episode/learning_reward", episode_learning_reward, step)
                score = length = moves = 0
                episode_learning_reward = 0.0
                state, info = env.reset()
                launch = True

            if step >= args.warmup and step % 4 == 0:
                loss, q = update(model, target, optimizer, replay.sample(32, device))
                if step % 100 == 0 or step == args.steps:
                    writer.add_scalar("train/loss", loss.item(), step)
                    writer.add_scalar("train/q", q.item(), step)
            if step % 10_000 == 0:
                target.load_state_dict(model.state_dict())
            if step % 1000 == 0 or step == args.steps:
                speed = step / (monotonic() - start)
                writer.add_scalar("train/steps_per_second", speed, step)
                writer.add_scalar("train/epsilon", epsilon, step)
                writer.add_scalar("train/movement_penalty", current_penalty, step)
                print(f"step={step} eps={epsilon:.3f} "
                      f"movement_penalty={current_penalty:.6f} steps/s={speed:.1f}", flush=True)
            if step % args.save_interval == 0 or step == args.steps:
                checkpoint = save_weights(model, run, step)
                print(f"step={step} checkpoint={checkpoint}", flush=True)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--capacity", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights")
    parser.add_argument("--movement-penalty", type=float, default=DEFAULT_MOVEMENT_PENALTY,
                        help="좌우 이동 행동 1회당 최대 비용 (기본값: %(default)s)")
    parser.add_argument("--movement-penalty-start", type=int,
                        default=DEFAULT_MOVEMENT_PENALTY_START,
                        help="이동 비용 없이 학습하는 초기 스텝 수 (기본값: %(default)s)")
    parser.add_argument("--movement-penalty-ramp-steps", type=int,
                        default=DEFAULT_MOVEMENT_PENALTY_RAMP_STEPS,
                        help="이동 비용이 최대값에 도달하기까지의 증가 기간 (기본값: %(default)s)")
    life_mode = parser.add_mutually_exclusive_group()
    life_mode.add_argument("--single-life", dest="single_life", action="store_true",
                           help="첫 번째 생명 손실 시 새 게임 시작 (기본값)")
    life_mode.add_argument("--full-game", dest="single_life", action="store_false",
                           help="전체 게임이 끝날 때까지 학습")
    parser.set_defaults(single_life=True)
    parser.add_argument("--save-interval", type=int, default=DEFAULT_SAVE_INTERVAL,
                        help="스텝별 가중치 저장 주기 (기본값: %(default)s)")
    args = parser.parse_args()
    if args.steps < 1 or args.capacity < 35 or args.warmup < 32:
        parser.error("steps >= 1, capacity >= 35, warmup >= 32")
    if args.save_interval < 1:
        parser.error("--save-interval은 1 이상이어야 합니다")
    if not np.isfinite(args.movement_penalty) or args.movement_penalty < 0:
        parser.error("--movement-penalty는 0 이상의 유한한 값이어야 합니다")
    if args.movement_penalty_start < 0:
        parser.error("--movement-penalty-start는 0 이상이어야 합니다")
    if args.movement_penalty_ramp_steps < 0:
        parser.error("--movement-penalty-ramp-steps는 0 이상이어야 합니다")
    train(args)
