"""형식 2 저장 파일을 한 번만 읽어 일반 Replay로 변환한다."""
import zlib

import numpy as np

from atari import HISTORY_LENGTH


def _copy(store, replay, source, length):
    # 전체 버퍼를 두 벌 할당하지 않고 압축 블록 하나씩 최종 위치에 복사한다.
    arrays = [getattr(replay, key) for key in store.fields]
    stride = sum(a[0].nbytes for a in arrays)
    while length:
        block, offset = divmod(source, store.block)
        row = store.db.execute("SELECT data FROM state WHERE id=?", (block,)).fetchone()
        if not row:
            raise ValueError("리플레이 블록 누락")
        raw = zlib.decompress(row[0])
        rows, extra = divmod(len(raw), stride)
        n = min(length, store.block - offset)
        if extra or not offset + n <= rows <= store.block:
            raise ValueError("잘못된 리플레이 블록 크기")
        pos = 0
        for a in arrays:
            src = np.ndarray((rows, *a.shape[1:]), dtype=a.dtype, buffer=raw, offset=pos)
            a[replay.count:replay.count+n] = src[offset:offset+n]
            pos += src.nbytes
        replay.count += n
        source += n
        length -= n


def restore_fifo(store, replay, meta):
    rings, active, legacy = meta["rings"], meta["active"], meta["legacy"]
    if len(rings) != 4 or sum(cap for cap, _, _ in rings) != replay.size:
        raise ValueError("저장된 리플레이 용량이 일치하지 않습니다.")
    print("[REPLAY] converting to FIFO", flush=True)
    replay.count = replay.first = 0
    # 전체 시각 정보는 없다. 미분류 잔여분을 먼저, 진행 중인 구간을 마지막에 둔다.
    tails, groups = [], []
    base = 0
    for i, (cap, count, first) in enumerate(rings):
        used = min(cap, count)
        if used:
            groups.append((i, base, cap, count, first))
        if used < cap and legacy:
            for epoch in (legacy // replay.size - 1, legacy // replay.size):
                origin = epoch * replay.size
                lo = max(0, legacy - replay.size, origin + base + used)
                hi = min(legacy, origin + base + cap)
                if lo < hi:
                    tails.append((lo, lo - origin, hi - lo))
        base += cap

    def rebase(begin, oldest, partial, ongoing=False):
        # 저장 당시의 절대 프레임 번호를 새 FIFO 좌표로 변환한다.
        end = replay.count
        starts = replay.start[begin:end]
        starts += begin - oldest
        np.maximum(starts, begin, out=starts)
        if partial:
            replay.valid[begin:min(end, begin + HISTORY_LENGTH - 1)] = False
        if not ongoing:
            replay.valid[end - 1] = False  # 다음 구간을 다음 상태로 쓰지 않는다.

    for oldest, source, length in sorted(tails):
        begin = replay.count
        _copy(store, replay, source, length)
        rebase(begin, oldest, True)
    for i, base, cap, count, first in sorted(groups, key=lambda g: g[0] == active):
        begin = replay.count
        oldest = max(0, count - cap)
        split = oldest % cap
        _copy(store, replay, base + split, min(cap, count) - split)
        _copy(store, replay, base, split)
        rebase(begin, oldest, oldest > 0, i == active)
        if i == active:
            replay.first = begin + max(0, first - oldest)
    if active is None:
        replay.first = replay.count
    print(f"[REPLAY] FIFO ready | frames={replay.count:,} | save pending", flush=True)
