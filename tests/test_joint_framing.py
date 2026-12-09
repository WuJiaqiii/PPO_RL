"""Reference-only navigation and optical replay contracts."""

from io import StringIO
from pathlib import Path
import unittest

import torch
import yaml

from pursuit_rl.joint_framing.navigation import NavigationBatch
from pursuit_rl.joint_framing.optics import frame_status, replay_detector
from pursuit_rl.vision.detections import CameraIntrinsics


class JointFramingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "configs" / "joint_framing.yaml"
        cls.config = yaml.safe_load(path.read_text())
        cls.camera = CameraIntrinsics(640, 480, 420, 420, 320, 240)

    def test_preset_route_and_observation_are_independent_of_optics(self):
        course = self.config["courses"][1]
        scene = self.config["navigation"]
        task = NavigationBatch(scene, course, 2, scene["steps"], 12, torch.device("cpu"))
        start = task.reference[0].clone()
        end = task.reference[-1].clone()
        for _ in range(scene["steps"]):
            self.assertEqual(task.observe().shape, (2, 7))
            task.step(task.pd(scene["teacher"]))
        self.assertTrue(torch.equal(start, task.reference[0]))
        self.assertTrue(torch.equal(end, task.reference[-1]))
        self.assertTrue(any(row["success"] for row in task.cases()))

    def test_visible_pixel_may_fail_margin_without_requiring_centering(self):
        points = torch.tensor(((460., 300.), (12., 240.), (320., 240.)))
        values = self.camera.features(points, torch.tensor((True, True, False)))
        seen, inside, room = frame_status(values, self.camera, .1)
        self.assertEqual(seen.tolist(), [True, True, False])
        self.assertEqual(inside.tolist(), [True, False, False])
        self.assertGreater(room[0], room[1])

    def test_replay_accounts_for_missing_detections_and_timestamp_gaps(self):
        source = StringIO(
            '{"timestamp_s":0.0,"valid":true,"u_px":320,"v_px":240}\n'
            '{"timestamp_s":0.1,"valid":false}\n'
            '{"timestamp_s":0.5,"valid":true,"u_px":12,"v_px":240}\n'
            '{"timestamp_s":0.6,"valid":true,"u_px":320,"v_px":240}\n'
        )
        result = replay_detector(source, self.camera, .1, .15)
        self.assertEqual(result["visible_frames"], 3)
        self.assertEqual(result["inner_frames"], 2)
        self.assertEqual(result["timing_gaps"], 1)
        self.assertAlmostEqual(result["visible_time_fraction"], 1 / 3)
        self.assertAlmostEqual(result["inner_time_fraction"], 1 / 6)
        self.assertAlmostEqual(result["longest_unobserved_s"], .4)


if __name__ == "__main__":
    unittest.main()
