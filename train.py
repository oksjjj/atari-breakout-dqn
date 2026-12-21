import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dqn import Replay, device_for, environment, greedy, network, update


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
            if step % 50_000 == 0 or step == args.steps:
                # CPU 가중치로 저장하여 다른 장치에서도 읽을 수 있게 한다.
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, run / "tmp.pt")
                (run / "tmp.pt").replace(run / "latest.pt")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--capacity", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights")
    args = parser.parse_args()
    if args.steps < 1 or args.capacity < 35 or args.warmup < 32:
        parser.error("steps >= 1, capacity >= 35, warmup >= 32")
    train(args)
