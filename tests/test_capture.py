import math
import unittest

import torch

from follow.capture import (
    CaptureCampaign,
    CaptureFlight,
    _segment_origin_distance,
    evaluate_capture,
)
from follow.train_capture import CaptureLearner
from follow.plant import Plant, exp_so3
from follow.runner import settings
from follow.fixedwing_motion import draw as fixedwing_target

try:
    from follow.airlib import Fleet, FixedWingFleet, LIB
except Exception:  # pragma: no cover - optional native backend
    Fleet, FixedWingFleet, LIB = None, None, None


CONFIG = "configs/capture_highspeed.yaml"


class CaptureTask(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def small(self):
        c = settings(CONFIG)
        c["long_range"].update(
            samples=1,
            seeds=[428101],
            acquire_s=20,
            windows_s=[20],
            fixed_s=20,
            warmup_s=10,
            shift_s=10,
            progress_s=10,
        )
        c["campaign"].update(families=["retain"], unseen=[])
        c["center_sigma_px"] = 0.25
        return c

    def test_config_and_target_ramp(self):
        c = settings(CONFIG)
        self.assertEqual(c["task"], "capture")
        self.assertEqual(c["capture"]["radius_m"], 1.0)
        self.assertEqual(c["world"]["speed_limit"], 70)
        from follow.fast_motion import draw

        path, info = draw("retain", 1, 0, 2000)
        self.assertGreater(info["target_max"], 49.0)
        self.assertLess(float((path[1] - path[0]).__abs__().max()), 2.0)

    def test_continuous_segment(self):
        a = torch.tensor([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        b = torch.tensor([[-3.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
        d = _segment_origin_distance(a, b)
        self.assertAlmostEqual(float(d[0]), 0.0, places=6)
        self.assertAlmostEqual(float(d[1]), 0.0, places=6)
        near = _segment_origin_distance(torch.tensor([[0.0, 2.0, 0.0]]), torch.tensor([[0.0, -2.0, 0.0]]))
        self.assertAlmostEqual(float(near), 0.0, places=6)

    def test_capture_evaluation(self):
        c = self.small()
        rows = evaluate_capture(c, {"capture": None}, 428101, "cpu")
        self.assertEqual(len(rows), 6)
        self.assertGreater(sum(r["captured"] for r in rows), 0)
        self.assertTrue(all(r["peak_speed"] <= 70.0 for r in rows))
        failed = [r for r in rows if not r["captured"]]
        self.assertTrue(all(r["failure"] != "timeout" for r in failed) or not failed)

    def test_capture_net_evaluation(self):
        from follow.ppo import Residual

        c = self.small()
        net = Residual(c).eval()
        rows = evaluate_capture(c, {"net": net}, 428101, "cpu")
        self.assertEqual(len(rows), 6)
        self.assertIn("captured", rows[0])

    def test_capture_trainer_step(self):
        c = self.small()
        c["long_range"].update(
            samples=1, seeds=[428101], acquire_s=8, windows_s=[8],
            fixed_s=8, warmup_s=2, shift_s=4, progress_s=4,
        )
        c["campaign"].update(families=["retain"], unseen=[])
        c["long_range"]["fit"].update(samples=1, chunk_s=2, chunks=1)
        e = CaptureCampaign(c, [("train", "ideal", 60)], 428101, "cpu", "train")
        s = CaptureFlight(c, e)
        learner = CaptureLearner(c, "cpu")
        stats = learner.ppo(s, 4)
        self.assertIn("capture_rate", stats)
        self.assertGreaterEqual(stats["capture_rate"], 0.0)

    def test_highspeed_airframe_reaches_70(self):
        c = settings(CONFIG)
        a = c["airframe"]
        p = Plant(1, "cpu")
        for key in ("hover_thrust", "gravity", "thrust_delta", "thrust_min", "thrust_max", "substeps"):
            if key in a:
                p.cfg["physics"][key] = a[key]
        p._rate_limits.fill_(a["rate_limit_rad_s"])
        p.u.tau_rate.fill_(a["tau_rate"])
        p.u.tau_thrust.fill_(a["tau_thrust"])
        p.u.drag.fill_(a["drag"])
        p.u.mass_ratio.fill_(a["mass"])
        p.u.rot = exp_so3(torch.tensor([[0.0, -math.radians(65.0), 0.0]]), p._eye)
        p.u.vel.zero_()
        action = torch.zeros(1, 4)
        action[0, 0] = 1.0
        for _ in range(15 * 50):
            p.integrate(action, p.dt)
        self.assertGreater(float(p.u.vel.norm()), 70.0)

    def _highspeed_plant(self):
        c = settings(CONFIG)
        a = c["airframe"]
        p = Plant(1, "cpu")
        for key in ("hover_thrust", "gravity", "thrust_delta", "thrust_min", "thrust_max", "substeps"):
            if key in a:
                p.cfg["physics"][key] = a[key]
        p._rate_limits.fill_(a["rate_limit_rad_s"])
        p.u.tau_rate.fill_(a["tau_rate"])
        p.u.tau_thrust.fill_(a["tau_thrust"])
        p.u.drag.fill_(a["drag"])
        p.u.mass_ratio.fill_(a["mass"])
        return p

    @unittest.skipUnless(LIB is not None and LIB.exists(), "build AirLib first")
    def test_highspeed_airlib_reaches_70(self):
        p = self._highspeed_plant()
        p.u.rot = exp_so3(torch.tensor([[0.0, -math.radians(65.0), 0.0]]), p._eye)
        p.u.vel.zero_()
        p.u.drag.fill_(0.1)
        fleet = Fleet(1, highspeed=True)
        action = torch.zeros(1, 4)
        action[0, 0] = 1.0
        wind = torch.zeros(1)
        for _ in range(15 * 50):
            fleet.step(p.u, action, wind)
        self.assertGreater(float(p.u.vel.norm()), 70.0)

    @unittest.skipUnless(LIB is not None and LIB.exists(), "build AirLib first")
    def test_capture_airlib_smoke(self):
        c = self.small()
        c.update(backend="airlib", wind_mps=0.0)
        c["center_sigma_px"] = 0.0
        rows = evaluate_capture(c, {"capture": None}, 428101, "cpu")
        self.assertGreater(sum(r["captured"] for r in rows), 0)

    def test_camera_modes_and_diagnostics(self):
        for mode in ("world", "body", "gimbal", "gimbal_servo"):
            c = self.small()
            c["center_sigma_px"] = 0.0
            c["world"]["camera"]["mode"] = mode
            rows = evaluate_capture(c, {"capture": None}, 428101, "cpu")
            self.assertEqual(len(rows), 6)
            self.assertTrue(all("fov_margin_min" in r for r in rows))
            self.assertTrue(all("visible_fraction" in r for r in rows))
        c = self.small()
        c["center_sigma_px"] = 0.0
        c["diagnostics"] = {"shadow": True}
        rows = evaluate_capture(c, {"capture": None}, 428101, "cpu")
        self.assertTrue(all(r["shadow"] for r in rows))

    def test_batch30_variants(self):
        import batch30

        c = settings("configs/capture_fixedwing.yaml")
        batch30.deep_update(c, batch30.VARIANTS["e2_gimbal"])
        self.assertEqual(c["world"]["camera"]["mode"], "gimbal")
        self.assertEqual(c["capture"]["guidance"], "apn_terminal")
        self.assertEqual(batch30.VARIANTS["e0_shadow"]["diagnostics"]["shadow"], True)

    def test_fixedwing_target_start_speed(self):
        import numpy as np
        for family in ("retain", "surge", "turns", "climb", "mixed"):
            path, info = fixedwing_target(family, 429101, 0, 400)
            speed = np.linalg.norm(np.diff(path[:200], axis=0), axis=1) * 50.0
            self.assertLess(abs(float(speed.mean()) - 100.0), 12.0)
            if family == "retain":
                self.assertAlmostEqual(float(speed.mean()), 100.0, delta=1.0)
            self.assertAlmostEqual(info["target_speed_mps"], 100.0)

    def test_fixedwing_config_airborne(self):
        c = settings("configs/capture_fixedwing.yaml")
        self.assertTrue(c["airframe"]["airlib_fixedwing"])
        self.assertEqual(c["start_modes"], ["matched"])
        self.assertEqual(c["motion_profile"], "fixedwing")
        self.assertAlmostEqual(c["airframe"]["thrust_delta"] / 9.81, 2.0, places=2)
        self.assertEqual(c["world"]["bounds_m"][:2], [10000, 10000])

    @unittest.skipUnless(LIB is not None and LIB.exists(), "build AirLib first")
    def test_fixedwing_airlib_retains(self):
        c = settings("configs/capture_fixedwing.yaml")
        c.update(backend="airlib", wind_mps=0.0)
        c["center_sigma_px"] = 0.0
        c["campaign"].update(families=["retain"], unseen=[])
        rows = evaluate_capture(c, {"capture": None}, 429101, "cpu")
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["captured"] for r in rows))


if __name__ == "__main__":
    unittest.main()
