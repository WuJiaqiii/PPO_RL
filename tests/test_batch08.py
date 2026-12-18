import unittest
import numpy as np
import torch
from scripts.b08_metrics import sweep, interaction
from scripts.run_batch08 import Joint, paired, sensor
from scripts.b07_env import Filming, FOLLOW
from scripts.run_position_hold import collect, Policy
from scripts.b04_precision import evaluate


class Batch08(unittest.TestCase):
    def test_threshold_and_exit(self):
        p = np.zeros((10, 2))
        p[0, :] = 0.3
        d = np.zeros_like(p)
        d[-1, 1] = 1
        grid = list(sweep(p, np.ones_like(p), d, 0))
        self.assertEqual(len(grid), 25)
        result = next(r for r in grid if r["cm"] == 30 and r["pct"] == 90)
        self.assertEqual(result["success"], 0.5)
        self.assertEqual(result["longest_bad_s"], 0.02)
        self.assertEqual(grid[-1]["success"], 0.5)

    def test_budget_and_reset(self):
        for pct in (0, 25, 50):
            env = Joint(8, "cpu", 22, 7, FOLLOW, pct)
            self.assertEqual(env.split, 8 - 8 * pct // 100)
            b, _, _ = collect(env, Policy("feedback"), 10)
            self.assertEqual(b[0].shape, (80, 13))
            self.assertTrue(all(t.isfinite().all() for t in b))

    def test_sensor_does_not_change_truth(self):
        e = Filming(4, "cpu", 71, 11, (4,))
        obs = e.observe()
        box = e.box.clone()
        shifted = sensor(e, obs, 1.1)
        self.assertTrue(torch.equal(e.box, box))
        self.assertTrue(torch.equal(obs[:, 3:], shifted[:, 3:]))
        self.assertFalse(torch.equal(obs[:, 0], shifted[:, 0]))

    def test_design(self):
        m = {"a": Policy("feedback")}
        self.assertEqual(evaluate(m, 19, 24, 2, 5, "cpu")[0]["case"], 19)
        self.assertAlmostEqual(interaction({9: 0.9, 11: 0.6, 18: 0.8, 19: 1}), -10)

        def row(arm, seed, x):
            return dict(
                arm=arm,
                seed=seed,
                case="R11",
                stage4=x,
                final_success=x,
                final_exit=0.0,
            )

        p = paired(
            [row("mixed_0", 1, 0.7), row("mixed_25", 1, 0.8), row("mixed_25", 2, 0.9)]
        )
        self.assertEqual(len(p), 1)
        self.assertAlmostEqual(p[0]["stage4_delta_pp"], 10)
