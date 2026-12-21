import unittest
from unittest.mock import patch

import numpy as np
import torch

from dqn import Replay, device_for, environment, network, update
from train import learning_reward


class TestDQN(unittest.TestCase):
    def test_device(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"),
                                    (False, False, "cpu")]:
            with patch("torch.cuda.is_available", return_value=cuda), \
                 patch("torch.backends.mps.is_available", return_value=mps):
                self.assertEqual(device_for("auto").type, expected)
                if not cuda:
                    with self.assertRaises(RuntimeError):
                        device_for("cuda")

    def test_replay(self):
        replay = Replay(6)
        for i in range(8):
            frame = np.full((1, 84, 84), i, np.uint8)
            replay.add(frame, 0, 0.995, frame + 1, i == 5, i == 6)
        with patch("numpy.random.randint", return_value=np.array([5, 6, 7])):
            x, y, _, r, terminal = replay.sample(3, "cpu")
        self.assertEqual((x[:, :, 0, 0]*255).tolist(), [[2,3,4,5], [6]*4, [7]*4])
        self.assertEqual((y[:, -1, 0, 0]*255).tolist(), [6,7,8])
        self.assertEqual(terminal.tolist(), [1,0,0])
        np.testing.assert_allclose(r.cpu().numpy(), [0.995, 0.995, 0.995])

    def test_training(self):
        device = device_for("auto")
        with environment() as env:
            state, _ = env.reset(seed=42)
            self.assertEqual(state.shape, (4, 84, 84))
            replay = Replay(40)
            for _ in range(32):
                nxt, reward, done, timeout, _ = env.step(1)
                replay.add(state, 1, learning_reward(reward, False, 0.0), nxt, done, timeout)
                state = env.reset()[0] if done or timeout else nxt
            model = network(env.action_space.n).to(device)
            target = network(env.action_space.n).to(device)
            before = model[-1].bias.detach().clone()
            loss, _ = update(model, target, torch.optim.Adam(model.parameters()),
                             replay.sample(32, device))
            self.assertTrue(torch.isfinite(loss).item())
            self.assertFalse(torch.equal(before, model[-1].bias))
