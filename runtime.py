"""실행 폴더, 중단 신호 및 재개용 상태 관리."""
import io
import re
import signal
import sqlite3
import sys
import traceback
import zlib
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

import ale_py
import numpy as np
import torch


def restore_best_step(run, data):
    if "best_step" in data:
        return data["best_step"]
    # 이전 체크포인트는 최고점만 저장했으므로 마지막 갱신 로그를 찾는다.
    last = None
    path = run / "train.log"
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                match = re.match(r"^(?:\[EVAL\]\s+)?step=([0-9,]+) .*\bbest=True\s*$", line)
                if match:
                    step = int(match[1].replace(",", ""))
                    if step <= data["step"]:
                        last = step
    return last


def best_fields(score, step):
    step_text = f"{step:,}" if step is not None else "N/A"
    return f" best={score:.2f}@{step_text}"


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def save_snapshot(model, run, name):
    atomic_save({k: v.cpu() for k, v in model.state_dict().items()}, run / f"{name}.pt")


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Stop:
    requested = False

    def __call__(self, *_):
        # 역전파나 DB 저장 도중 예외를 발생시키지 않는다.
        self.requested = True


@contextmanager
def session(resume):
    if resume:
        run = Path(resume)
        if not (run / "resume.sqlite").is_file():
            raise FileNotFoundError(f"재개 파일이 없습니다: {run}/resume.sqlite")
    else:
        run = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run.mkdir(parents=True)
    stop = Stop()
    old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with (run / "train.log").open("a", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                try:
                    yield run, stop
                except Exception:
                    traceback.print_exc(file=log)
                    raise
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def capture(env):
    raw = env.env.unwrapped
    return dict(ale=raw.ale.cloneSystemState().serialize(),
                raw=torch.from_numpy(np.stack(env.raw)),
                history=torch.from_numpy(np.stack(env.history)),
                lives=int(env.info["lives"]), rng=env.rng.bit_generator.state,
                gym_rng=raw.np_random.bit_generator.state)


def restore(env, state, seed):
    env.reset(seed=seed, random_start=False)
    raw = env.env.unwrapped
    raw.ale.restoreSystemState(ale_py.ALEState(state["ale"]))
    raw.np_random.bit_generator.state = state["gym_rng"]
    env.rng.bit_generator.state = state["rng"]
    for name in ("raw", "history"):
        queue = getattr(env, name)
        queue.clear()
        queue.extend(state[name].numpy())
    env.info = {"lives": state["lives"]}
    return np.stack(env.history), env.info


def compact(batch):
    if batch is None:
        return None
    # 정규화된 화면 두 묶음만 uint8로 되돌려 저장한다.
    return [(t.cpu() * 255).round().byte() if i < 2 else t.cpu()
            for i, t in enumerate(batch)]


def expand(batch, device):
    if batch is None:
        return None
    return tuple(t.to(device).float() / 255 if i < 2 else t.to(device)
                 for i, t in enumerate(batch))


def pack(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return zlib.compress(buf.getvalue(), 1)


def unpack(data):
    return torch.load(io.BytesIO(zlib.decompress(data)), map_location="cpu", weights_only=True)


class Checkpoint:
    """하나의 트랜잭션으로 학습 상태와 바뀐 리플레이 블록을 함께 교체한다."""
    block = 1024
    fields = ("frames", "start", "actions", "rewards", "terminal", "valid")

    def __init__(self, run, algorithm):
        self.db = sqlite3.connect(run / "resume.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, data BLOB)")
        self.algorithm = algorithm
        self.saved = 0

    def load(self):
        row = self.db.execute("SELECT data FROM state WHERE id=-1").fetchone()
        if not row:
            raise ValueError("완료된 저장 시점이 없습니다.")
        data = unpack(row[0])
        if data["algorithm"] != self.algorithm or data["format"] not in (1, 2):
            raise ValueError("알고리즘 또는 저장 형식이 일치하지 않습니다.")
        return data

    def save(self, data, replay=None):
        data = dict(data, format=1, algorithm=self.algorithm, torch_rng=torch.get_rng_state())
        with self.db:
            if replay is not None:
                data.update(count=replay.count, first=replay.first, buffer_index=replay.buffer_index,
                            buffer=compact(replay.buffer))
                # 순환 경계를 넘으면 배열 끝과 시작 부분을 모두 기록한다.
                length = min(replay.count - self.saved, replay.size)
                begin = (replay.count - length) % replay.size
                used = min(replay.size, replay.count)
                for lo, hi in [(begin, min(begin + length, replay.size)),
                               (0, max(0, begin + length - replay.size))]:
                    if lo >= hi:
                        continue
                    for i in range(lo // self.block, (hi - 1) // self.block + 1):
                        sl = slice(i * self.block, min(used, (i + 1) * self.block))
                        chunk = b"".join(getattr(replay, k)[sl].tobytes() for k in self.fields)
                        self.db.execute("INSERT OR REPLACE INTO state VALUES (?,?)",
                                        (i, zlib.compress(chunk, 1)))
            self.db.execute("INSERT OR REPLACE INTO state VALUES (-1,?)", (pack(data),))
        if replay is not None:
            self.saved = replay.count

    def restore_replay(self, replay, data, device):
        replay.buffer_index = data["buffer_index"]
        if data["buffer"] is not None:
            replay.buffer = expand(data["buffer"], device)
        if data["format"] == 2:
            from migrate_replay import restore_fifo
            restore_fifo(self, replay, data["partitions"])
            self.saved = 0  # 첫 저장에서 재배열한 전체 블록을 같은 트랜잭션으로 교체한다.
            return
        replay.count = self.saved = data["count"]
        replay.first = data["first"]
        used = min(replay.count, replay.size)
        for start in range(0, used, self.block):
            row = self.db.execute("SELECT data FROM state WHERE id=?", (start // self.block,)).fetchone()
            if not row:
                raise ValueError("저장된 리플레이 블록이 누락되었습니다.")
            chunk = zlib.decompress(row[0])
            offset = 0
            for key in self.fields:
                dest = getattr(replay, key)[start:min(start + self.block, used)]
                dest[:] = np.frombuffer(chunk, dest.dtype, dest.size, offset).reshape(dest.shape)
                offset += dest.nbytes
            if offset != len(chunk):
                raise ValueError("리플레이 배열 크기가 일치하지 않습니다.")
