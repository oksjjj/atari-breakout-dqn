import argparse

import numpy as np
import torch

from dqn import device_for, environment, greedy, network


def evaluate(args):
    device = device_for(args.device)
    env = environment(args.render)
    env.action_space.seed(args.seed)
    model = None
    if args.weights:
        model = network(env.action_space.n)
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        model.to(device).eval()
    print(f"device={device} policy={'greedy' if model else 'random'}")
    fire = env.unwrapped.get_action_meanings().index("FIRE")
    scores = []
    for episode in range(args.episodes):
        state, info = env.reset(seed=args.seed + episode)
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
        print(f"episode={episode + 1} score={score}")
        scores.append(score)
    print(f"mean={np.mean(scores):.2f}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes >= 1")
    evaluate(args)
