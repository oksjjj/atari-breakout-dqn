"""python -m PPO.train --device mps"""
import argparse
from contextlib import ExitStack
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from atari import CLEAR_SCORE, EVAL_SEED
from atari import device_for, environment, pixels
from playback import play
from runtime import best_fields, restore_best_step
from runtime import Checkpoint, capture, restore, save_snapshot, session
from .agent import Agent, policy_actor, optimize


def train(args):
    with session("PPO", args.resume) as (run, stop), ExitStack() as stack:
        store = Checkpoint(run, "PPO")
        stack.callback(store.db.close)
        data = store.load() if args.resume else None
        if data:
            # 학습률과 clip 감소 일정의 기준은 재개 전 목표와 동일하게 유지한다.
            vars(args).update(data["settings"])
        device = device_for(args.device)
        n = args.envs
        torch.manual_seed(args.seed)
        envs = [stack.enter_context(environment(training=True)) for _ in range(n)]
        model = Agent(envs[0].action_space.n).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.00025, eps=1e-5)
        best_step = None
        step, best, scores = 0, -float("inf"), [0.0] * n
        if data:
            best_step = restore_best_step(run, data)
            step, best, scores = data["step"], data["best"], data["scores"]
            model.load_state_dict(data["model"])
            optimizer.load_state_dict(data["optimizer"])
            obs = [restore(e, data["envs"][i], args.seed+i) for i, e in enumerate(envs)]
            for i, env in enumerate(envs):
                env.episode_score = scores[i]
                if scores[i] >= CLEAR_SCORE:
                    obs[i] = env.reset()
                    scores[i] = 0.0
            torch.set_rng_state(data["torch_rng"])
            data.clear()
        else:
            obs = [e.reset(seed=args.seed+i) for i, e in enumerate(envs)]
        writer = stack.enter_context(SummaryWriter(str(run), purge_step=step+1 if args.resume else None))
        settings = {k: v for k, v in vars(args).items() if k not in ("device", "resume")}
        writer.add_text("config", str(settings), step)
        print(f"device={device} run={run} algorithm=PPO start={step:,} target={args.steps:,}", flush=True)
        while step < args.steps:
            rollout = []
            fraction = 1 - step / args.steps
            optimizer.param_groups[0]["lr"] = 0.00025 * fraction
            prev = step
            for _ in range(min(args.horizon, (args.steps-step)//n)):
                states = np.stack([x for x, _ in obs])
                with torch.no_grad():
                    dist, values = model(pixels(states, device))
                    # CPU 난수 하나로 샘플링과 미니배치 순서를 재현한다.
                    actions = torch.multinomial(dist.probs.cpu(), 1).squeeze(1)
                    logp = dist.log_prob(actions.to(device))
                rewards = np.zeros(n, np.float32)
                terminals = np.zeros(n, np.float32)
                for i, env in enumerate(envs):
                    nxt, reward, done, timeout, info = env.step(int(actions[i]))
                    scores[i] += reward
                    rewards[i] = np.sign(reward)
                    lost = info["lives"] < obs[i][1]["lives"]
                    terminals[i] = done or timeout or lost
                    if done or timeout:
                        writer.add_scalar("episode/score", scores[i], step+i+1)
                        scores[i] = 0.0
                        obs[i] = env.reset()
                    elif lost:
                        obs[i] = env.resume()
                    else:
                        obs[i] = nxt, info
                rollout.append((states, actions.numpy(), logp.cpu().numpy(),
                                values.cpu().numpy(), rewards, terminals))
                step += n
            with torch.no_grad():
                _, bootstrap = model(pixels(np.stack([x for x, _ in obs]), device))
            loss = optimize(model, optimizer, rollout, bootstrap.cpu().numpy(), device, 0.1*fraction)
            writer.add_scalar("train/loss", loss, step)
            evaluate_now = args.eval_interval and step//args.eval_interval > prev//args.eval_interval
            log = ""
            if evaluate_now and not stop.requested:
                model.eval()
                results = play(model, device, EVAL_SEED, episodes=args.episodes, max_frames=None,
                               actor=policy_actor(model, device, EVAL_SEED), verbose=False, stop=stop)
                model.train()
                if len(results) == args.episodes:
                    mean = float(np.mean(results))
                    writer.add_scalar("validation/mean_score", mean, step)
                    log = f" eval_mean={mean:.2f}"
                    if mean > best:
                        best = mean
                        best_step = step
                        save_snapshot(model, run, "best")
                        log += " best=True"
                    else:
                        log += best_fields(best, best_step)
            save = (stop.requested or step == args.steps or evaluate_now
                    or step//args.save_interval > prev//args.save_interval)
            if save or step//10000 > prev//10000:
                print(f"step={step:,} loss={loss:.4f}{log}", flush=True)
            if save:
                store.save(dict(step=step, settings=settings, best=best, best_step=best_step, scores=scores,
                                model=model.state_dict(), optimizer=optimizer.state_dict(),
                                envs=[capture(e) for e in envs]))
                save_snapshot(model, run, "latest")
                writer.flush()
                print(f"saved step={step:,} resume={run}", flush=True)
                if stop.requested:
                    break


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto", choices=["cpu", "cuda", "mps", "auto"])
    p.add_argument("--steps", type=int, default=50_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--resume", help="PPO 실행 폴더. 기존 학습 일정과 설정을 복원합니다.")
    p.add_argument("--eval-interval", type=int, default=250_000)
    p.add_argument("--save-interval", type=int, default=125_000)
    p.add_argument("--episodes", type=int, default=30)
    a = p.parse_args()
    if min(a.steps, a.envs, a.horizon, a.save_interval, a.episodes) < 1 or a.eval_interval < 0:
        p.error("모든 크기는 양수여야 합니다. 평가 생략은 --eval-interval 0")
    if a.steps % a.envs:
        p.error("--steps는 --envs의 배수여야 합니다.")
    return a


if __name__ == "__main__":
    train(parse_args())
