import importlib.util
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from scripts.run_batch05 import plan
from scripts.b05_distribution import Distribution, Mixed
from scripts.b05_diagnostics import windows


class Batch05(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_plan(self):
        jobs = plan("ABCDE", [301, 302, 303], range(501, 506), ["PPO_Adam", "SAC_Adam"])
        self.assertEqual(len(set(jobs)), 52)
        self.assertEqual(sum(s == "B" for s, *_ in jobs), 18)

    def test_window_is_mutually_exclusive(self):
        x = np.zeros((60, 5, 4), dtype=np.float32)
        x[-50, 1, 0] = 0.1
        x[-2, 2, 1] = 0.2
        x[-1, 3, :3] = 0.2
        x[-1, 4, 3] = 1
        w = {r["frames"]: code.tolist() for r, code in windows(x)}
        self.assertEqual(w[1], [0, 0, 0, 7, 8])
        self.assertEqual(w[50], [0, 1, 2, 7, 8])
        self.assertEqual(w[25], [0, 0, 2, 7, 8])

    def test_original_distribution(self):
        a = Mixed(20, "cpu", 123, 5)
        b = Distribution(20, "cpu", 123, 5, "B00", 0.1)
        for _ in range(3):
            for x, y in zip(
                a.transition(torch.zeros(20, 4)), b.transition(torch.zeros(20, 4))
            ):
                torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_random_force_resets(self):
        b = Distribution(8, "cpu", 123, 5, "B02", 0.8)
        b.transition(torch.zeros(8, 4))
        last = b.random_force.clone()
        b.reset(torch.arange(8) % 2 == 0)
        self.assertTrue((b.random_force[::2] == 0).all())
        torch.testing.assert_close(b.random_force[1::2], last[1::2])

    def test_curriculum(self):
        for f, cases in [(0.0, {0}), (0.5, {3, 5}), (0.99, {0, 3, 5, 8})]:
            b = Distribution(128, "cpu", 123, 5, "B04", f)
            self.assertEqual(set(b.case.flatten().tolist()), cases)

    @unittest.skipUnless(
        importlib.util.find_spec("sb3_contrib"), "Install requirements-batch05.txt"
    )
    def test_resume(self):
        from scripts.b05_pendulum import run

        with tempfile.TemporaryDirectory() as tmp:
            for alg in ["PPO_Adam", "LSTM_Adam", "TD3_Adam", "SAC_Adam"]:

                def trial(name, blocks):
                    folder = Path(tmp) / (name + alg)
                    folder.mkdir(exist_ok=True)
                    return run(folder, alg, 301, blocks, 200, True, lambda *_: None)

                full = trial("full", 2)
                trial("part", 1)
                resumed = trial("part", 2)
                self.assertAlmostEqual(
                    full["score"], resumed["score"], places=5, msg=alg
                )
