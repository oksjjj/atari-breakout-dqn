"""python -m PPO.evaluate --weights PPO/runs/RUN_ID/best.pt --render"""
import argparse
import numpy as np
import torch

from atari import EVAL_EPISODES, EVAL_SEED
from atari import device_for, environment
from playback import play
from .agent import Agent, policy_actor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--render", action="store_true")
    p.add_argument("--seed", type=int, help="렌더링은 기본 무작위, 그 외에는 고정 시드")
    p.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes >= 1")
    if args.seed is None:
        if args.render:
            args.seed = int(np.random.default_rng().integers(0, 2**31))
            print(f"seed={args.seed}", flush=True)
        else:
            args.seed = EVAL_SEED
    device = device_for(args.device)
    with environment() as env:
        model = Agent(env.action_space.n)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.to(device).eval()
    lives = []
    scores = play(model, device, args.seed, episodes=args.episodes, render=args.render,
                  actor=policy_actor(model, device, args.seed), remaining_lives=lives)
    if scores:
        print(f"mean_score={np.mean(scores):.2f} mean_lives={np.mean(lives):.2f}")


if __name__ == "__main__":
    main()
