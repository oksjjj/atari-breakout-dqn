import argparse
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from collections import deque
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from config import (
    ADAM_LR, CLEAR_SCORE, BATCH_SIZE, EVAL_INTERVAL, EVAL_SEED, VALIDATION_EPISODES, PROGRESS_INTERVAL,
    HISTORY_LENGTH, REPLAY_CAPACITY, TARGET_INTERVAL, TRAIN_SEED, TRAIN_STEPS,
    UPDATE_INTERVAL, VALIDATION_SIZE, WARMUP, TD_CLIP,
)
from dqn import (Replay, life_penalty, device_for, environment, epsilon_at,
                 network, select_action, td_values, update)
from evaluate import play


def save_snapshot(model, run, name):
    tmp = run / f"{name}.tmp"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, tmp)
    tmp.replace(run / f"{name}.pt")


class Tee:
    """터미널 출력을 유지하면서 실행별 로그 파일에도 기록한다."""

    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def train(args):
    run = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True, exist_ok=True)
    with (run / "train.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                _train(args, run)
            except (Exception, KeyboardInterrupt):
                # 터미널에는 예외를 다시 전달하고 파일에는 종료 원인을 남긴다.
                traceback.print_exc(file=log)
                raise


def _train(args, run):
    device = device_for(args.device)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if not args.eval_interval:
        eval_config = "evaluation=off"
    elif args.eval_steps is None:
        eval_config = f"episodes={VALIDATION_EPISODES}"
    else:
        eval_config = f"eval_steps={args.eval_steps}"
    print(f"device={device} run={run} optimizer=Adam capacity={args.capacity} {eval_config}", flush=True)
    with environment(training=True) as env, SummaryWriter(str(run)) as writer:
        model = network(env.action_space.n)
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        model.to(device)
        target = deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        replay = Replay(args.capacity, rng)
        writer.add_text("config", str({**vars(args), "optimizer": "Adam"}))
        scores = deque(maxlen=100)
        state, info = env.reset(seed=args.seed, random_start=False)
        fire = env.env.unwrapped.get_action_meanings().index("FIRE")
        launch = True
        boundary = game_over = False
        score = length = penalties = 0
        validation_batch = None
        best_score = -float("inf")
        start = monotonic()
        for step in range(1, args.steps + 1):
            # 원본의 numSteps는 생명 종료 상태도 하나의 관측 스텝으로 계산한다.
            previous_steps = step - 1
            epsilon = epsilon_at(previous_steps, args.warmup)
            if not boundary:
                action = fire if launch else select_action(model, state, device, epsilon, rng, env.action_space.n)

            if previous_steps == args.warmup + 1:
                validation_batch = replay.sample(VALIDATION_SIZE, device)
            if previous_steps > args.warmup and previous_steps % UPDATE_INTERVAL == 0:
                loss, q = update(model, target, optimizer, replay.sample(BATCH_SIZE, device))
                if previous_steps % 100 == 0:
                    writer.add_scalar("train/loss", loss.item(), step)
                    writer.add_scalar("train/q", q.item(), step)

            if boundary:
                # 중간 생명 손실은 학습 이력만 끊고 게임 자체를 다시 시작하지 않는다.
                state, info = env.reset() if game_over else env.resume()
                launch = True
                boundary = game_over = False
            else:
                nxt, reward, done, timeout, new_info = env.step(action)
                launch = False
                life_lost = new_info["lives"] < info["lives"]
                score += reward
                game_over = done or timeout or score >= CLEAR_SCORE
                penalty = life_penalty(info["lives"], new_info["lives"])
                penalties += penalty
                boundary = game_over or life_lost
                replay.add(state, action, reward, nxt, boundary, penalty=penalty)
                state, info = nxt, new_info
                length += 1
                if game_over:
                    writer.add_scalar("episode/raw_score", score, step)
                    score += penalties
                    scores.append(score)
                    writer.add_scalar("episode/score", score, step)
                    writer.add_scalar("episode/mean100", np.mean(scores), step)
                    writer.add_scalar("episode/length", length, step)
                    score = length = penalties = 0

            # 평가가 중단되어도 동기화 시점의 가중치는 보존한다.
            sync = step % TARGET_INTERVAL == 0
            if sync:
                target.load_state_dict(model.state_dict())
            if sync or step == args.steps:
                save_snapshot(model, run, "latest")

            # 주기적 평가에서는 Replay Buffer와 optimizer를 수정하지 않는다.
            # 독립 환경으로 학습 중인 게임을 보존하고 동일한 검증 seed를 사용한다.
            eval_log = ""
            best_log = ""
            if args.eval_interval and step % args.eval_interval == 0:
                raw_scores = []
                evaluation_start = monotonic()
                model.eval()
                try:
                    if args.eval_steps is None:
                        results = play(model, device, EVAL_SEED, episodes=VALIDATION_EPISODES,
                                       policy_epsilon=0.0, verbose=False, raw_scores=raw_scores)
                    else:
                        results = play(model, device, EVAL_SEED, step_budget=args.eval_steps,
                                       max_frames=None, raw_scores=raw_scores)
                finally:
                    model.train()
                start += monotonic() - evaluation_start
                writer.add_scalar("validation/episodes", len(results), step)
                eval_log = " eval_mean=N/A"
                if results:
                    writer.add_scalar("validation/raw_mean_score", np.mean(raw_scores), step)
                    mean_score = float(np.mean(results))
                    eval_log = f" eval_mean={mean_score:.2f}"
                    writer.add_scalar("validation/mean_score", mean_score, step)
                    if mean_score > best_score:
                        best_score = mean_score
                        save_snapshot(model, run, "best")
                        best_log = " best=True"
                if args.eval_steps is not None:
                    eval_log += f" episodes={len(results)}"
                if validation_batch is not None:
                    with torch.no_grad():
                        q, y, max_q = td_values(model, target, validation_batch)
                        writer.add_scalar("validation/mean_q", max_q.mean().item(), step)
                        writer.add_scalar("validation/td_error", (y - q).abs().clamp_max(TD_CLIP).mean().item(), step)
            if eval_log or step % PROGRESS_INTERVAL == 0 or step == args.steps:
                speed = step / max(monotonic() - start, 1e-9)
                writer.add_scalar("train/steps_per_second", speed, step)
                writer.add_scalar("train/epsilon", epsilon, step)
                # count는 순환 저장 이후에도 증가하므로 실제 저장량은 용량으로 제한한다.
                used = min(replay.count, replay.size)
                fill = 100 * used / replay.size
                writer.add_scalar("replay/fill_percent", fill, step)
                print(f"step={step:,}{eval_log} eps={epsilon:.3f} steps/s={speed:.1f} "
                      f"replay={used:,}({fill:.1f}%){best_log}", flush=True)



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--capacity", type=int, default=REPLAY_CAPACITY)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--weights")
    parser.add_argument("--lr", type=float, default=ADAM_LR, help="Adam 학습률")
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL,
                        help="학습 중 검증 주기 (0: 검증 생략)")
    parser.add_argument("--eval-steps", type=int,
                        help="기존 검증 방식으로 전환할 때 사용할 행동 스텝 수")
    args = parser.parse_args()
    if args.steps < 1 or args.capacity < BATCH_SIZE + HISTORY_LENGTH or args.warmup < BATCH_SIZE:
        parser.error(f"steps >= 1, capacity >= {BATCH_SIZE + HISTORY_LENGTH}, warmup >= {BATCH_SIZE}")
    if args.eval_interval < 0 or (args.eval_steps is not None and args.eval_steps < 1):
        parser.error("eval-interval >= 0, eval-steps >= 1")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr은 양의 유한한 값이어야 합니다")
    return args


if __name__ == "__main__":
    train(parse_args())
