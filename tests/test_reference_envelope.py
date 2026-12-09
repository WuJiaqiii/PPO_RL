"""Reference interpolation, virtual boundaries, and the three-axis observation contract."""

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_reference_envelope import DEFAULT, configuration
from pursuit_rl.reference_envelope.navigation import OBS_DIM, ReferenceBatch, limits


class ReferenceEnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, *_ = configuration(DEFAULT)
        cls.scene = cls.config["scene"]
        cls.device = torch.device("cpu")

    def make(self, course):
        return ReferenceBatch(self.scene, course, 2, 215, self.device)

    def test_virtual_limits_and_reference_endpoints(self):
        low, high = limits(self.scene)
        self.assertEqual(low, (-1500, -1500, 30))
        self.assertEqual(high, (1500, 1500, 130))
        for course in self.config["courses"] + self.config["holdout"]:
            task = self.make(course)
            ends = torch.tensor([course["waypoints_m"][0], course["waypoints_m"][-1]], dtype=torch.float32)
            self.assertTrue(torch.equal(task.reference[[0, -1]], ends))
            self.assertTrue(bool(((task.reference >= task.low) & (task.reference <= task.high)).all()))
            self.assertEqual(task.observations().shape, (2, OBS_DIM))

    def test_altitude_exit_is_recorded(self):
        task = self.make(self.config["holdout"][0])
        task.position[:, 2] = 30.01
        command = torch.tensor([[0., 0., -1.], [0., 0., 0.]])
        task.step(command)
        self.assertEqual(task.exited.tolist(), [True, False])
        for _ in range(task.steps - 1):
            task.step(task.pd())
        self.assertTrue(task.cases()[0]["out_of_bounds"])
        self.assertFalse(task.cases()[0]["success"])

    def test_horizontal_command_limit_is_a_vector_limit(self):
        task = self.make(self.config["courses"][0])
        for _ in range(task.steps):
            task.step(torch.ones(2, 3))
        self.assertLessEqual(float(task.velocity[0, :2].norm()), self.scene["horizontal_speed_mps"])
        self.assertLessEqual(float(task.velocity[0, 2]), self.scene["vertical_speed_mps"])


if __name__ == "__main__":
    unittest.main()
