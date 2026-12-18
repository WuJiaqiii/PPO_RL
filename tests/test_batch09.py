import unittest
import torch
from scripts.b09_boxes import BoxFilter, fit_gain, Panel
from scripts.train_batch09 import CameraTraining
from scripts.b07_env import FOLLOW


class Boxes(unittest.TestCase):
    def test_gain(self):
        truth = torch.full((50, 2), 0.06)
        det = truth * torch.tensor([0.9, 1.1])
        det[:15] *= 2
        torch.testing.assert_close(fit_gain(det, truth), torch.tensor([0.9, 1.1]))
        det[0, 1] = 0
        with self.assertRaises(ValueError):
            fit_gain(det, truth)

    def test_outlier_and_reset(self):
        f = BoxFilter(1.0)
        mask = torch.ones(2, dtype=torch.bool)
        x = torch.tensor([[0.5, 0.5, 0.10, 0.10]]).repeat(2, 1)
        f(x, mask)
        x[:, 2:] = 0.2
        f.reset(torch.tensor([True, False]))
        y = f(x, mask)
        torch.testing.assert_close(x[0], y[0])
        self.assertLess(y[1, 2].item(), 0.11)
        f(x, ~mask)
        torch.testing.assert_close(x, f(x, mask))

    def test_pairing(self):
        x = torch.full((12, 4), 0.1)
        y = Panel("combined", 22, 3, "cpu", torch.ones(2))(
            x, torch.ones(12, dtype=torch.bool)
        )
        for m in y.chunk(4):
            torch.testing.assert_close(m, y[:3])
        torch.testing.assert_close(x[:, :2], y[:, :2])

    def test_zero_bias_and_repeat_obs(self):
        a = CameraTraining(16, "cpu", 51, 50, FOLLOW, "episode")
        b = CameraTraining(16, "cpu", 51, 50, FOLLOW, "clean")
        bias = a.bias.clone()
        for _ in range(3):
            action = torch.zeros(16, 4)
            obs, r, bad, t = a.transition(action)
            _, r0, bad0, _ = b.transition(action)
            torch.testing.assert_close(r, r0)
            torch.testing.assert_close(bad, bad0)
            torch.testing.assert_close(a.observe(), obs)
            torch.testing.assert_close(a.bias, bias)
            a.reset(bad)
            b.reset(bad0)
