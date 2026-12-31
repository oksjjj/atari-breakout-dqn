import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dqn import Replay
from partitioned import PartitionedReplay, bucket, capacities
from runtime import Checkpoint


def state(t):
    return np.broadcast_to(np.arange(t, t + 4).astype(np.uint8)[:, None, None], (4, 84, 84))


def append(replay, region, t, terminal=False):
    replay.route(region, state(t))
    replay.add(state(t), t, 1, state(t+1), terminal)


class PartitionTests(unittest.TestCase):
    def test_capacity_and_threshold(self):
        self.assertEqual(capacities(2_000_000), (700000, 300000, 700000, 300000))
        self.assertEqual([bucket(s, n) for s in (False, True) for n in (108, 11, 10, 0)],
                         [0, 0, 1, 1, 2, 2, 3, 3])

    def test_transition_and_independent_wrap(self):
        replay = PartitionedReplay(200)
        for t, region in enumerate([0, 0, 1, 1, 2, 3]):
            append(replay, region, t)
        self.assertFalse(replay.rings[0].terminal[4])
        self.assertEqual(replay.rings[0]._stack(np.array([5]))[0, :, 0, 0].tolist(), [2, 3, 4, 5])
        first = replay.rings[0].frames.copy()
        for t in range(6, 120):
            append(replay, 3, t)
        np.testing.assert_array_equal(first, replay.rings[0].frames)
        self.assertEqual(replay.usage(), [6, 6, 5, 30])
        self.check_history(replay)

    def check_history(self, replay):
        for ring, _, lo, hi in replay._ranges():
            idx = np.arange(lo, hi)
            idx = idx[ring.valid[idx % ring.size]]
            actions = ring.actions[idx % ring.size]
            for delta in (0, 1):
                frames = ring._stack(idx + delta)[:, :, 0, 0]
                expected = (actions[:, None] + np.arange(4) + delta).astype(np.uint8)
                np.testing.assert_array_equal(frames, expected)

    def test_old_and_new_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Checkpoint(Path(tmp), "DQN_Large")
            self.addCleanup(store.db.close)
            store.block = 16
            old = Replay(200)
            for t in range(317):
                old.add(state(t), t, 1, state(t+1), False)
            store.save({}, old)
            replay = PartitionedReplay(200)
            store.restore_replay(replay, store.load(), "cpu")
            self.assertEqual(replay.usage(), [0]*4)
            self.assertEqual(sum(replay.occupied()), 200)
            self.check_history(replay)
            for t in range(317, 350):
                append(replay, (t // 8) % 4, t)
            self.check_history(replay)
            replay.sample(32, "cpu")
            store.save({}, replay)
            for t in range(350, 425):
                append(replay, 1, t)
            store.save({}, replay)
            copy = PartitionedReplay(200)
            store.restore_replay(copy, store.load(), "cpu")
            self.assertEqual(copy.metadata(), replay.metadata())
            self.check_history(copy)
            for key in replay.fields:
                np.testing.assert_array_equal(getattr(copy, key), getattr(replay, key))
            for a, b in zip(replay.sample(32, "cpu"), copy.sample(32, "cpu")):
                self.assertTrue(torch.equal(a, b))

    def test_sparse_resume_and_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Checkpoint(Path(tmp), "DQN_Large")
            self.addCleanup(store.db.close)
            store.block = 32
            replay = PartitionedReplay(200)
            append(replay, 3, 4, True)
            store.save({}, replay)
            append(replay, 2, 21)
            store.save({}, replay)
            restored = PartitionedReplay(200)
            store.restore_replay(restored, store.load(), "cpu")
            self.assertTrue(restored.rings[3].terminal[3])
            self.assertEqual(restored.active, 2)
            append(restored, 2, 22)
            self.check_history(restored)
