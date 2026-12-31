"""DQN_Large 학습. python -m train --resume runs/RUN_ID"""
import argparse
from collections import deque
from contextlib import closing
from copy import deepcopy
from time import monotonic

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import config as cfg
from endgame import STALL_LIMIT, Endgame, WALL_SCORE, brick_count, game_status, second_wall
from partitioned import PartitionedReplay, bucket
from dqn import CenteredRMSprop, epsilon_at, td_values, update
from atari import CLEAR_SCORE, EVAL_SEED, HISTORY_LENGTH, device_for, environment, network, select_action
from playback import DQN_POLICY, play
from runtime import best_fields, restore_best_step
from runtime import Checkpoint, capture, compact, expand, restore, save_snapshot, session


def train(args, *, build_network=network):
    with session(args.resume) as (run, stop):
        # 이전 실행의 resume.sqlite에 저장된 모델 식별자를 유지한다.
        store = Checkpoint(run, "DQN_Large")
        with closing(store.db), environment(training=True) as env:
            data = store.load() if args.resume else None
            if data:
                target_steps = args.steps
                vars(args).update(data["settings"])
                if target_steps is not None:
                    args.steps = target_steps
            elif args.steps is None:
                args.steps = cfg.TRAIN_STEPS
            first = data["step"] if data else 0
            if args.steps <= first:
                raise ValueError(f"--steps는 현재 스텝 {first:,}보다 큰 총 목표값이어야 합니다.")
            with SummaryWriter(str(run), purge_step=first + 1 if data else None) as writer:
                learn(args, env, run, stop, writer, store, data, first, build_network)


def recheck_best(run, device, budget, stop, seed, build_network=network):
    path = run / "best.pt"
    if not path.is_file():
        return -float("inf")
    label = f"[RECHECK] seed={seed}"
    # 가중치를 읽을 때 생성하는 평가용 네트워크가 학습 난수에 영향을 주지 않도록 한다.
    with torch.random.fork_rng(devices=[]):
        results = play(None, device, seed, weights=path, step_budget=budget,
                       build_network=build_network, progress_label=label,
                       max_frames=None, verbose=False, stop=stop)
    if stop.requested:
        return None
    if not results:
        print(f"{label} | 100% | eval_mean=N/A n=0 skipped={results.skipped}", flush=True)
        return None
    mean = float(np.mean(results))
    print(f"{label} | 100% | eval_mean={mean:.2f} n={len(results)} skipped={results.skipped}", flush=True)
    return mean


def resume_best(run, data, args, device, stop, build_network=network):
    score = data["best"]
    step = restore_best_step(run, data)
    policy = data.get("best_policy")
    seed = data.get("validation_seed", EVAL_SEED)
    if not (run / "best.pt").is_file():
        return -float("inf"), None, DQN_POLICY, seed
    if args.eval_interval and policy != DQN_POLICY:
        updated = recheck_best(run, device, args.eval_steps, stop, seed, build_network)
        if stop.requested:
            return None
        if updated is not None:
            return updated, step, DQN_POLICY, seed
        seed += 1
        print("recheck=pending" + best_fields(score, step), flush=True)
    return score, step, policy, seed


def log_behavior(writer, scores, episode, step, score, length, stages, stage2):
    """생명 단위가 아닌 한 게임의 원점수를 기록한다."""
    scores.append(score)
    stages.append(bool(stage2))
    history = list(scores)
    stage_rate = float(np.mean(stages))
    clear_rate = float(np.mean(np.asarray(history[-100:]) >= CLEAR_SCORE))
    writer.add_scalar("episode/stage2_rate", stage_rate, step)
    writer.add_scalar("episode/clear_rate", clear_rate, step)
    mean = float(np.mean(history[-100:]))
    delta = "N/A"
    if len(history) == 200:
        change = mean - float(np.mean(history[:100]))
        delta = f"{change:+.2f}"
        writer.add_scalar("episode/delta100", change, step)
    writer.add_scalar("episode/score", score, step)
    writer.add_scalar("episode/mean100", mean, step)
    writer.add_scalar("episode/length", length, step)
    print(f"[EP]    {step:>13,} | ep={episode:>7,} | score={score:>3g} | "
          f"mean100={mean:6.2f} | len={length:>6,}", flush=True)
    if episode == 1 or episode % 10 == 0:
        print(f"[TREND] {step:>13,} | delta100={delta} | "
              f"stage2={stage_rate:.1%} | clear={clear_rate:.1%}", flush=True)


def learn(args, env, run, stop, writer, store, data, first, build_network):
    device = device_for(args.device)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    settings = {k: v for k, v in vars(args).items() if k not in ("weights", "resume", "device")}
    writer.add_text("config", str(settings), first)
    print(f"device={device} run={run} optimizer=CenteredRMSprop lr={args.lr} "
          f"capacity={args.capacity:,} eval_steps={args.eval_steps:,} start={first:,} target={args.steps:,}", flush=True)
    model = build_network(env.action_space.n)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.to(device)
    target = deepcopy(model).eval()
    optimizer = CenteredRMSprop(model.parameters(), lr=args.lr)
    replay = PartitionedReplay(args.capacity, rng)
    scores = deque(maxlen=200)
    stages = deque(maxlen=100)
    endgame = Endgame(data.get("endgame") if data else None)
    episode = 0
    validation_batch = None
    if data:
        model.load_state_dict(data["model"])
        target.load_state_dict(data["target"])
        optimizer.load_state_dict(data["optimizer"])
        store.restore_replay(replay, data, device)
        if data["validation"] is not None:
            validation_batch = expand(data["validation"], device)
        scores.extend(data["scores"])
        stages.extend(data.get("stages", [s > WALL_SCORE for s in list(scores)[-100:]]))
        episode = data.get("behavior_episodes", 0)
        restored = resume_best(run, data, args, device, stop, build_network)
        if restored is None:
            print("재평가 중단. 기존 재개 파일을 유지합니다.", flush=True)
            return
        best_score, best_step, best_policy, validation_seed = restored
        score, length, boundary, game_over = data["episode"]
        state, info = restore(env, data["env"], args.seed)
        env.episode_score = score
        if score >= CLEAR_SCORE:  # 이전 버전에서 이미 클리어한 채 저장한 게임
            boundary = game_over = True
            scores.append(score)
            stages.append(True)
            score = length = 0
        elif not boundary and endgame.scoreless >= STALL_LIMIT:
            print(f"[STALL] resume | {game_status(env, endgame.scoreless)} | reset", flush=True)
            endgame.discard_stalled(replay, state)
            score = length = 0
            boundary = game_over = True
        rng.bit_generator.state = data["rng"]
        torch.set_rng_state(data["torch_rng"])
        data.clear()
        print(f"[REPLAY] {replay.summary()}", flush=True)
        print(f"resumed step={first:,} replay={sum(replay.occupied()):,}", flush=True)
    else:
        state, info = env.reset(seed=args.seed, random_start=False)
        boundary = game_over = False
        score = length = 0
        best_score = -float("inf")
        best_step = None
        best_policy, validation_seed = DQN_POLICY, EVAL_SEED

    start = monotonic()
    for step in range(first + 1, args.steps + 1):
        previous = step - 1
        epsilon = epsilon_at(previous, args.warmup)
        if not boundary:
            endgame.stage2 |= second_wall(score, env.raw[-1])
            region = bucket(endgame.stage2, brick_count(env.raw[-1]))
            action = select_action(model, state, device, epsilon, rng, env.action_space.n)
        if previous == args.warmup + 1:
            validation_batch = replay.sample(cfg.VALIDATION_SIZE, device)
        if previous > args.warmup and previous % cfg.UPDATE_INTERVAL == 0:
            loss, q = update(model, target, optimizer, replay.sample(cfg.BATCH_SIZE, device))
            if previous % 100 == 0:
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/q", q.item(), step)
        if boundary:
            if game_over:
                endgame.stage2 = False
            state, info = env.reset() if game_over else env.resume()
            boundary = game_over = False
        else:
            nxt, reward, done, timeout, after = env.step(action)
            game_over = done or timeout
            boundary = game_over or after["lives"] < info["lives"]
            stalled = not boundary and reward == 0 and endgame.scoreless + 1 >= STALL_LIMIT
            if stalled:
                boundary = game_over = True
            replay.route(region, state)
            endgame.record(replay, state, action, reward, nxt, boundary)
            state, info = nxt, after
            score += reward
            length += 1
            if stalled:
                print(f"[STALL] train step={step:,} | {game_status(env, STALL_LIMIT)} | reset", flush=True)
                score = length = 0
            elif game_over:
                episode += 1
                log_behavior(writer, scores, episode, step, score, length, stages,
                             endgame.stage2 or second_wall(score, env.raw[-1]))
                score = length = 0

        if step % cfg.TARGET_INTERVAL == 0:
            target.load_state_dict(model.state_dict())
        log = ""
        best_suffix = ""
        if args.eval_interval and step % args.eval_interval == 0 and not stop.requested:
            before = monotonic()
            # 미완료 재평가만 다시 시도한다. 두 모델의 시드와 평가 예산은 동일하게 유지한다.
            if best_policy != DQN_POLICY:
                updated = recheck_best(run, device, args.eval_steps, stop, validation_seed, build_network)
                if updated is not None:
                    best_score, best_policy = updated, DQN_POLICY
                    print("rechecked" + best_fields(best_score, best_step), flush=True)
            model.eval()
            label = f"[EVAL]  step={step:,}"
            results = play(model, device, validation_seed, step_budget=args.eval_steps,
                           progress_label=label,
                           max_frames=None, verbose=False, stop=stop)
            model.train()
            start += monotonic() - before
            if not stop.requested:
                writer.add_scalar("validation/episodes", len(results), step)
                writer.add_scalar("validation/skipped", results.skipped, step)
                log = f" eval_mean=N/A n=0 skipped={results.skipped}"
                if results:
                    mean = float(np.mean(results))
                    writer.add_scalar("validation/mean_score", mean, step)
                    log = f" eval_mean={mean:.2f} n={len(results)} skipped={results.skipped}"
                    if best_policy != DQN_POLICY:
                        best_suffix = " recheck=pending" + best_fields(best_score, best_step)
                    elif mean > best_score:
                        best_score = mean
                        best_step = step
                        best_policy = DQN_POLICY
                        save_snapshot(model, run, "best")
                        best_suffix = " best=True"
                    else:
                        best_suffix = best_fields(best_score, best_step)
                if best_policy != DQN_POLICY:
                    validation_seed += 1
                if validation_batch is not None:
                    with torch.no_grad():
                        q, y, max_q = td_values(model, target, validation_batch)
                        writer.add_scalar("validation/mean_q", max_q.mean().item(), step)
                        writer.add_scalar("validation/td_error", (y-q).abs().clamp_max(1).mean().item(), step)

        end = stop.requested or step == args.steps
        if end or log or step % cfg.PROGRESS_INTERVAL == 0:
            speed = (step-first) / max(monotonic()-start, 1e-9)
            used = sum(replay.occupied())
            fill = 100 * used / replay.size
            writer.add_scalar("train/steps_per_second", speed, step)
            writer.add_scalar("train/epsilon", epsilon, step)
            writer.add_scalar("train/effective_epsilon", epsilon, step)
            writer.add_scalar("replay/fill_percent", fill, step)
            if log:
                print(f"{label} | 100% |{log}{best_suffix}", flush=True)
            # TensorBoard는 기존 주기를 유지하고 화면과 텍스트 로그만 간소화한다.
            if end or step % 25_000 == 0:
                print(f"[TRAIN] {step:>13,} | eps={epsilon:.4f} | "
                      f"{speed:.1f} steps/s | replay={fill:.1f}%", flush=True)
                print(f"[REPLAY] {replay.summary()}", flush=True)
                print(f"[GAME]  {game_status(env, endgame.scoreless)}", flush=True)
        if end or step % args.save_interval == 0:
            before = monotonic()
            store.save(dict(step=step, settings=settings, model=model.state_dict(),
                            target=target.state_dict(), optimizer=optimizer.state_dict(),
                            best=best_score, best_step=best_step, best_policy=best_policy,
                            validation_seed=validation_seed, scores=list(scores), rng=rng.bit_generator.state,
                            behavior_episodes=episode, stages=list(stages), endgame=endgame.snapshot(),
                            episode=(score, length, boundary, game_over), env=capture(env),
                            validation=compact(validation_batch)), replay)
            save_snapshot(model, run, "latest")
            writer.flush()
            start += monotonic() - before
            print(f"[SAVE]  {step:>13,} | saved" + (f" resume={run}" if end else ""), flush=True)
            if stop.requested:
                break


def parse_args(description=__doc__, *, default_capacity=cfg.REPLAY_CAPACITY):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--steps", type=int, help="누적 목표 스텝")
    p.add_argument("--capacity", type=int, default=default_capacity)
    p.add_argument("--warmup", type=int, default=cfg.WARMUP)
    p.add_argument("--seed", type=int, default=cfg.TRAIN_SEED)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--weights", help="가중치만 사용해 새 실행 시작")
    mode.add_argument("--resume", help="기존 실행 폴더. 장치와 총 목표 외에는 저장된 설정 사용")
    p.add_argument("--lr", type=float, default=cfg.RMSPROP_LR)
    p.add_argument("--save-interval", type=int, default=cfg.SAVE_INTERVAL)
    p.add_argument("--eval-interval", type=int, default=cfg.EVAL_INTERVAL)
    p.add_argument("--eval-steps", type=int, default=cfg.EVAL_STEPS)
    a = p.parse_args()
    if a.capacity < cfg.BATCH_SIZE + HISTORY_LENGTH or a.warmup < cfg.BATCH_SIZE:
        p.error("capacity >= 36, warmup >= 32")
    if a.save_interval < 1 or a.eval_interval < 0 or a.eval_steps < 1:
        p.error("save-interval >= 1, eval-interval >= 0, eval-steps >= 1")
    if not np.isfinite(a.lr) or a.lr <= 0 or (a.steps is not None and a.steps < 1):
        p.error("학습률과 목표 스텝은 양수여야 합니다.")
    return a


if __name__ == "__main__":
    train(parse_args())
