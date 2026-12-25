"""작은 CPU 실험으로 직렬화와 연속 학습의 동등성을 확인한다."""
import tempfile
import unittest
from contextlib import chdir, closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from DQN import train
from PPO import train as ppo
from PPO.agent import gae
from DQN.dqn import Replay
from runtime import Checkpoint, Stop


class TestResume(unittest.TestCase):
    def test_ring(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Checkpoint(Path(tmp), "DQN")
            with closing(store.db):
                store.block = 5
                replay = Replay(17)
                rng = np.random.default_rng(33)
                for step in range(56):
                    img = rng.integers(256, size=(1, 84, 84), dtype=np.uint8)
                    replay.add(img, 1, step, img, step % 7 == 0)
                    if step % 11 == 0:
                        store.save({}, replay)
                        restored = Replay(17)
                        store.restore_replay(restored, store.load(), "cpu")
                        n = min(replay.count, replay.size)
                        for field in store.fields:
                            np.testing.assert_array_equal(getattr(replay, field)[:n],
                                                          getattr(restored, field)[:n])

    def test_gae_boundary(self):
        rewards = np.array([[1.], [3.], [5.]], dtype=np.float32)
        adv, _ = gae(rewards, rewards * 0, np.array([[0.], [1.], [0.]]),
                     np.array([2.]), gamma=1, lam=1)
        np.testing.assert_allclose(adv[:, 0], [4, 3, 7])

    def check_run(self, module, name, options, event):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            def run(*opts):
                with patch("sys.argv", ["train", "--device", "cpu", *opts]):
                    module.train(module.parse_args())
                return sorted(Path(name, "runs").iterdir())[-1]

            a = run(*options)
            real = getattr(module, event)

            def request_stop(*args, **kwargs):
                result = real(*args, **kwargs)
                Stop.requested = True
                return result

            with patch.object(Stop, "requested", False), patch.object(module, event, request_stop):
                b = run(*options)
            self.assertNotEqual(a, b)
            run("--resume", str(b))
            expected = torch.load(a / "latest.pt", weights_only=True)
            actual = torch.load(b / "latest.pt", weights_only=True)
            for key in expected:
                torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)

    def test_dqn(self):
        self.check_run(train, "DQN", ["--steps", "81", "--warmup", "32", "--capacity", "50",
                                     "--eval-interval", "0"], "update")

    def test_ppo(self):
        self.check_run(ppo, "PPO", ["--steps", "64", "--envs", "2", "--horizon", "16",
                                    "--eval-interval", "0"], "optimize")
