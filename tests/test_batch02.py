import unittest
import numpy as np
import torch
from scripts.hold_audit import audit, Policy
from scripts.offline_crop import clips, benchmark, smooth


class BatchTests(unittest.TestCase):
    def test_pairing(self):
        torch.set_num_threads(1)
        m = Policy("feedback")
        for case in [0, 6, 8]:
            rows, x = audit({"left": m, "right": m}, case, 10, 4, 8, "cpu")
            np.testing.assert_allclose(x[:, 0], x[:, 1], atol=1e-6)
            self.assertAlmostEqual(rows[0]["rmse_m"], rows[1]["rmse_m"], places=6)

    def test_full_frame(self):
        for i in range(9):
            b = clips(i, 32, 30, 150)
            self.assertTrue((np.abs(b[..., :2] - 0.5) + b[..., 2:] / 2 <= 0.5).all())
            np.testing.assert_array_equal(b, clips(i, 32, 30, 150))

    def test_static(self):
        rows, _ = benchmark(clips(0, 42, 5, 150))
        for r in rows:
            self.assertEqual(r["visible"], 1)
            self.assertLess(r["center_rms"], 1e-12)

    def test_smoothing(self):
        x = clips(5, 11, 2, 25)[..., :2]
        d = np.diff(np.eye(25), axis=0)
        expected = np.linalg.solve(np.eye(25) + 16 * d.T @ d, x.reshape(25, -1))
        np.testing.assert_allclose(smooth(x, 16).reshape(25, -1), expected)

    def test_clipping(self):
        b = clips(2, 44, 10, 150)
        rows, x = benchmark(b)
        self.assertLess(rows[0]["visible"], 1)
        self.assertTrue(((x[:, 4:] >= 0.23) & (x[:, 4:] <= 0.77)).all())
