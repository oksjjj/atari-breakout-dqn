"""작은 CPU 실험으로 직렬화와 연속 학습의 동등성을 확인한다."""
from types import SimpleNamespace
import tempfile
import unittest
from contextlib import chdir, closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from DQN import train
from DQN_Large import train as large
from PPO import train as ppo
from PPO.agent import gae
from DQN.dqn import Replay
from runtime import Checkpoint, Stop, best_fields, restore_best_step


class TestResume(unittest.TestCase):
    @patch("DQN.train.play", return_value=[])
    def test_empty_recheck_keeps_best(self, play):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            path = run / "best.pt"
            path.write_bytes(b"original")
            args = SimpleNamespace(eval_interval=250000, eval_steps=125000)
            data = dict(best=710.5, best_step=500000, best_policy="old")
            stop = Stop()
            result = train.resume_best(run, data, args, "cpu", stop)
            self.assertEqual(result, (710.5, 500000, "old", train.EVAL_SEED + 1))
            self.assertEqual(path.read_bytes(), b"original")
            play.assert_called_once()
            self.assertEqual(play.call_args.kwargs["weights"], path)
            play.return_value = [600, 800]
            self.assertEqual(train.resume_best(run, data, args, "cpu", stop),
                             (700, 500000, train.DQN_POLICY, train.EVAL_SEED))
            self.assertEqual(path.read_bytes(), b"original")
            stop.requested = True
            self.assertIsNone(train.resume_best(run, data, args, "cpu", stop))

    def test_best_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            data = {"step": 800000}
            self.assertIsNone(restore_best_step(run, data))
            (run / "train.log").write_text(
                "step=250,000 eval_mean=8.00 best=True\n"
                "step=500,000 eval_mean=9.00 best=True\n"
                "step=750,000 eval_mean=7.00\n"
                "step=1,000,000 eval_mean=10.00 best=True\n", encoding="utf-8")
            self.assertEqual(restore_best_step(run, data), 500000)
            data["best_step"] = 250000
            self.assertEqual(restore_best_step(run, data), 250000)
            self.assertEqual(best_fields(9, 500000), " best_score=9.00 best_step=500,000")
            self.assertEqual(best_fields(9, None), " best_score=9.00 best_step=N/A")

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

    def check_run(self, module, name, options, event, *, trainer=None):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            def run(*opts):
                with patch("sys.argv", ["train", "--device", "cpu", *opts]):
                    module.train(module.parse_args())
                return sorted(Path(name, "runs").iterdir())[-1]

            a = run(*options)
            trainer = trainer or module
            real = getattr(trainer, event)

            def request_stop(*args, **kwargs):
                result = real(*args, **kwargs)
                Stop.requested = True
                return result

            with patch.object(Stop, "requested", False), patch.object(trainer, event, request_stop):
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

    def test_replay_capacity_defaults(self):
        with patch("sys.argv", ["train"]):
            self.assertEqual(train.parse_args().capacity, 1_000_000)
            self.assertEqual(large.parse_args().capacity, 2_000_000)
        with patch("sys.argv", ["train", "--capacity", "64"]):
            self.assertEqual(large.parse_args().capacity, 64)

    def test_dqn_large(self):
        model = large.large_network(4)
        self.assertEqual([layer.out_channels for layer in model if isinstance(layer, torch.nn.Conv2d)],
                         [64, 128, 128])
        self.assertEqual(model[-3].out_features, 512)
        self.check_run(large, "DQN_Large", ["--steps", "48", "--warmup", "32", "--capacity", "50",
                                           "--eval-interval", "0"], "update", trainer=train)

    def test_ppo(self):
        self.check_run(ppo, "PPO", ["--steps", "64", "--envs", "2", "--horizon", "16",
                                    "--eval-interval", "0"], "optimize")
