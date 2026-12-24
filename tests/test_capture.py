import math
import unittest

import torch

from follow.capture import _segment_origin_distance, evaluate_capture
from follow.config import settings
from follow.fixedwing_motion import draw as fixedwing_target

try:
    from follow.airlib import FixedWingFleet, LIB
except Exception:  # pragma: no cover - optional native backend
    FixedWingFleet, LIB = None, None


CONFIG = "configs/capture_fixedwing.yaml"


class CaptureTask(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def small(self):
        c = settings(CONFIG)
        c["long_range"].update(
            samples=1,
            seeds=[429101],
            acquire_s=20,
            windows_s=[20],
            fixed_s=20,
            warmup_s=10,
            shift_s=10,
            progress_s=10,
        )
        c["campaign"].update(families=["retain"], unseen=[])
        c["center_sigma_px"] = 0.0
        c.update(backend="airlib", wind_mps=0.0)
        return c

    def test_config(self):
        c = settings(CONFIG)
        self.assertTrue(c["airframe"]["airlib_fixedwing"])
        self.assertEqual(c["task"], "capture")
        self.assertEqual(c["capture"]["radius_m"], 1.0)
        self.assertEqual(c["capture"]["guidance"], "pd")
        self.assertEqual(c["start_modes"], ["matched"])
        self.assertEqual(c["world"]["camera"]["mode"], "world")
        self.assertEqual(c["world"]["bounds_m"][:2], [10000, 10000])

    def test_continuous_segment(self):
        a = torch.tensor([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        b = torch.tensor([[-3.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
        d = _segment_origin_distance(a, b)
        self.assertAlmostEqual(float(d[0]), 0.0, places=6)
        self.assertAlmostEqual(float(d[1]), 0.0, places=6)

    def test_fixedwing_target_start_speed(self):
        import numpy as np

        for family in ("retain", "surge", "turns", "climb", "mixed"):
            path, info = fixedwing_target(family, 429101, 0, 400, 100.0)
            speed = np.linalg.norm(np.diff(path[:200], axis=0), axis=1) * 50.0
            self.assertLess(abs(float(speed.mean()) - 100.0), 12.0)
            if family == "retain":
                self.assertAlmostEqual(float(speed.mean()), 100.0, delta=1.0)
            self.assertAlmostEqual(info["target_speed_mps"], 100.0)

    def test_fixedwing_config_airborne(self):
        c = settings(CONFIG)
        self.assertTrue(c["airframe"]["airlib_fixedwing"])
        self.assertEqual(c["start_modes"], ["matched"])
        self.assertEqual(c["motion_profile"], "fixedwing")
        self.assertAlmostEqual(c["airframe"]["thrust_delta"] / 9.81, 2.0, places=2)
        self.assertEqual(c["world"]["bounds_m"][:2], [10000, 10000])

    def test_b33_profile(self):
        c = settings("configs/capture_fixedwing_b33.yaml")
        self.assertEqual(c["world"]["camera"]["mode"], "gimbal_servo")
        self.assertEqual(c["world"]["camera"]["gimbal_servo_rate_deg_s"], 180.0)
        self.assertEqual(c["capture"]["guidance"], "apn")
        self.assertTrue(c["capture"]["approach_speed_control"])
        self.assertEqual(c["capture"]["approach_range_m"], 100.0)
        self.assertEqual(c["capture"]["approach_margin_mps"], 8.0)

    def test_guidance_helpers(self):
        import torch
        from follow.guidance import approach_speed_limit, body_los, vertical_pn

        rng = torch.tensor([[5.0], [20.0]])
        speed = approach_speed_limit(
            torch.tensor([120.0, 120.0]), rng.squeeze(1), torch.tensor([100.0, 100.0]),
            8.0, 100.0, 0.0,
        )
        self.assertEqual(speed.tolist(), [108.0, 108.0])
        raw = torch.tensor([[-5.0, 0.0, 0.0]])
        az, el = body_los(raw, torch.eye(3).unsqueeze(0))[1:]
        self.assertAlmostEqual(float(az[0]), 0.0, places=5)
        self.assertAlmostEqual(float(el[0]), 0.0, places=5)
        self.assertGreater(float(vertical_pn(torch.tensor([[0.0, 0.0, -9.81]]), 0.5)[0]), 0.0)

    def test_gimbal_helpers(self):
        import torch
        from follow.gimbal import desired_angles, servo_step

        pan, tilt = desired_angles(torch.tensor([[5.0, 1.0, 0.0]]))
        self.assertGreater(float(pan[0]), 0.19)
        state = servo_step(
            torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1),
            pan, tilt, pan, tilt, torch.tensor([False]), 0.02,
            torch.tensor([1.3]), torch.tensor([0.9]), torch.tensor([3.0]),
            torch.tensor([10.0]), torch.tensor([12.0]), torch.tensor([1.0]),
        )
        self.assertEqual(len(state), 7)
        self.assertTrue(bool(state[6][0]))

    def test_b36_profiles(self):
        a = settings("configs/capture_fixedwing_b36_reacquire.yaml")
        b = settings("configs/capture_fixedwing_b36_delay.yaml")
        self.assertTrue(a["capture"]["reacquire"])
        self.assertTrue(a["capture"]["coast_target"])
        self.assertEqual(a["capture"]["radius_m"], 0.25)
        self.assertTrue(b["capture"]["delay_compensate"])
        self.assertEqual(b["capture"]["guidance"], "pn")

    def test_wilson_interval(self):
        from validate import wilson

        p, lo, hi = wilson(150, 150)
        self.assertEqual(p, 1.0)
        self.assertAlmostEqual(lo, 0.975, places=3)
        self.assertEqual(hi, 1.0)

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("matplotlib")
        and __import__("importlib").util.find_spec("PIL"),
        "visualization dependencies not installed",
    )
    def test_camera_projection_math(self):
        import numpy as np
        from follow.visualize import _project

        own = np.zeros(3)
        target = np.array([10.0, 1.0, 1.0])
        u, v, ru, rv, w, h = _project(target, own, np.eye(3), 0.3, 0.5, 0.8888889, 1920, 1080)
        self.assertAlmostEqual(u, 0.55 * 1920, places=3)
        self.assertAlmostEqual(v, 0.58888889 * 1080, places=3)
        self.assertAlmostEqual(ru, 14.4, places=2)
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

    def test_batch30_variants(self):
        import batch30

        c = settings(CONFIG)
        batch30.deep_update(c, batch30.VARIANTS["e2_gimbal_apn"])
        self.assertEqual(c["world"]["camera"]["mode"], "gimbal")
        self.assertEqual(c["capture"]["guidance"], "apn")
        batch30.deep_update(c, batch30.VARIANTS["e2_servo_apn"])
        self.assertEqual(c["world"]["camera"]["mode"], "gimbal_servo")
        self.assertEqual(batch30.VARIANTS["e3_ppo_apn"]["capture"]["guidance"], "apn")
        batch30.deep_update(c, batch30.VARIANTS["e2_servo_fast_ff"])
        self.assertEqual(c["world"]["camera"]["mode"], "gimbal_servo")
        self.assertEqual(c["world"]["camera"]["gimbal_servo_rate_deg_s"], 180.0)
        self.assertEqual(batch30.VARIANTS["e3_ppo_servo_fast_apn"]["capture"]["guidance"], "apn")

    @unittest.skipUnless(LIB is not None and LIB.exists(), "build AirLib first")
    def test_fixedwing_airlib_retains(self):
        c = self.small()
        rows = evaluate_capture(c, {"capture": None}, 429101, "cpu")
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("fov_margin_min" in r for r in rows))
        self.assertTrue(all(r["shadow"] is False for r in rows))

    @unittest.skipUnless(LIB is not None and LIB.exists(), "build AirLib first")
    def test_camera_modes(self):
        for mode in ("world", "body", "gimbal", "gimbal_servo"):
            c = self.small()
            c["world"]["camera"]["mode"] = mode
            rows = evaluate_capture(c, {"capture": None}, 429101, "cpu")
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(0.0 <= float(r["visible_fraction"]) <= 1.0 for r in rows))
            self.assertTrue(all(math.isfinite(float(r["fov_margin_min"])) for r in rows))


if __name__ == "__main__":
    unittest.main()
