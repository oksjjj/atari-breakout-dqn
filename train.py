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

from dqn import Replay, device_for, environment, greedy, network, update


DEFAULT_SAVE_INTERVAL = 100_000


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
    print(f"device={device} run={run}", flush=True)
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
    fire = env.unwrapped.get_action_meanings().index("FIRE")
    launch = True
    score = length = 0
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
            replay.add(state, action, reward, nxt, done, timeout)
            launch = new_info["lives"] < info["lives"]
            state, info = nxt, new_info
            score += reward
            length += 1
            if done or timeout:
                scores.append(score)
                writer.add_scalar("episode/score", score, step)
                writer.add_scalar("episode/mean100", np.mean(scores), step)
                writer.add_scalar("episode/length", length, step)
                score = length = 0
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
                print(f"step={step} eps={epsilon:.3f} steps/s={speed:.1f}", flush=True)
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
    parser.add_argument("--save-interval", type=int, default=DEFAULT_SAVE_INTERVAL,
                        help="스텝별 가중치 저장 주기 (기본값: %(default)s)")
    args = parser.parse_args()
    if args.steps < 1 or args.capacity < 35 or args.warmup < 32:
        parser.error("steps >= 1, capacity >= 35, warmup >= 32")
    if args.save_interval < 1:
        parser.error("--save-interval은 1 이상이어야 합니다")
    train(args)
