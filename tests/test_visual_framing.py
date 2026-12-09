"""Contract checks for detector input and the asymmetric visual PPO path."""

from io import StringIO
from pathlib import Path
import unittest

import torch
import yaml

from pursuit_rl.vision.detections import CameraIntrinsics, read_detection_features
from pursuit_rl.vision.framing import STATE_DIM
from pursuit_rl.vision.training import collect_dagger, create_policy, fit_dagger, make_batch, optimize_ppo


class VisualFramingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        path = Path(__file__).resolve().parents[1] / "configs" / "visual_framing.yaml"
        cls.config = yaml.safe_load(path.read_text())
        cls.camera = CameraIntrinsics(**cls.config["camera"])
        cls.device = torch.device("cpu")

    def test_detection_validity_distinguishes_center_from_missing(self):
        stream = StringIO('{"timestamp_s":1,"valid":true,"u_px":320,"v_px":240}\n'
                          '{"timestamp_s":2,"valid":false}\n'
                          '{"timestamp_s":3,"valid":true,"u_px":740,"v_px":240}\n')
        observed = [row["actor_features"] for row in read_detection_features(stream, self.camera)]
        self.assertEqual(observed, [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        invalid = StringIO('{"timestamp_s":1,"valid":false}\n{"timestamp_s":1,"valid":false}\n')
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(read_detection_features(invalid, self.camera))

    def test_critic_sees_script_parameters_but_actor_uses_cached_detection(self):
        task = make_batch(self.camera, self.config, self.config["courses"][0], 2, 51, self.device, True)
        before = task.observe().clone()
        state = task.critic_state().clone()
        task.marker_parameters = task.marker_parameters + 0.2
        self.assertTrue(torch.equal(before, task.observe()))
        self.assertFalse(torch.equal(state, task.critic_state()))
        self.assertEqual(state.shape, (2, STATE_DIM))

    def test_dagger_and_ppo_use_distinct_actor_optimizers(self):
        torch.manual_seed(51)
        course = self.config["courses"][0]
        teacher = self.config["teacher"]
        task = make_batch(self.camera, self.config, course, 2, 51, self.device, True)
        model = create_policy(self.config, "asymmetric", self.device)
        options = dict(self.config["training"], imitation_updates=1, imitation_batch_size=8, segment_steps=4)
        data, labels = collect_dagger(model, task, teacher)
        self.assertEqual(tuple(labels.shape), (16, 2))
        self.assertTrue(torch.equal(labels[:, 1], torch.zeros(16)))
        outcome = fit_dagger(model, data, labels, options)
        self.assertEqual(outcome["updates"], 1)
        self.assertFalse(model.actor_optimizer.state)
        ppo_task = make_batch(self.camera, self.config, course, 2, 52, self.device, True)
        stats = optimize_ppo(model, ppo_task, "asymmetric", options)
        self.assertEqual(stats["transitions"], 16)
        self.assertEqual(len(stats["segments"]), 2)
        self.assertTrue(model.critic_optimizer.state)


if __name__ == "__main__":
    unittest.main()
