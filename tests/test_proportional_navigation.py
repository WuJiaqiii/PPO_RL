import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pursuit_rl.guidance import PurePNVelocityGuidance, pn_velocity_command, pure_pn_acceleration
from run_cooperative_pn_comparison import (
    EXPERIMENT, apply_launch, load_experiment, make_command, observed_own_state,
    paired, rollout, validate_round,
)


class PurePNTests(unittest.TestCase):
    def test_turn_rate_reference_holds_speed_and_preserves_guidance_state(self):
        h = torch.tensor([[1., 0., 0.]])
        guide = PurePNVelocityGuidance(h, 3.5)
        r = torch.tensor([[100., 20., 0.]])
        own = torch.tensor([[3.5, 0., 0.]])
        command, _ = guide.command(r, torch.zeros_like(own), own, .02)
        self.assertAlmostEqual(float(command.norm()), 3.5, places=6)
        self.assertGreater(float(command[0, 1]), 0)
        # Zero LOS rate on a later observation retains the accumulated direction.
        next_command, _ = guide.command(own, torch.zeros_like(own), own, .02)
        self.assertTrue(torch.allclose(next_command, command))

    def test_turn_reference_does_not_amplify_measured_vertical_launch_noise(self):
        h = torch.tensor([[1., 0., 0.]])
        guide = PurePNVelocityGuidance(h, 3.5)
        r = torch.tensor([[300., 0., 0.]])
        own = torch.tensor([[.1, 0., .2]])
        command, _ = guide.command(r, torch.zeros_like(own), own, .02)
        self.assertLess(float(command[0, 2]), 0)  # Corrective, not thrust along launch noise.
        self.assertLess(abs(float(command[0, 2])), .01)
        self.assertAlmostEqual(float(command.norm()), 3.5, places=6)

    def test_lateral_to_own_velocity_and_correct_turn_sign(self):
        r = torch.tensor([[100.0, 20.0, 0.0]])
        own = torch.tensor([[10.0, 0.0, 0.0]])
        a, omega = pure_pn_acceleration(r, -own, own, 3.0)
        self.assertGreater(float(a[0, 1]), 0.0)
        self.assertTrue(torch.allclose((a * own).sum(-1), torch.zeros(1)))
        self.assertGreater(float((a * r).sum()), 0.0)  # PPN, not LOS-normal TPN.
        self.assertAlmostEqual(float(omega[0, 2]), 200 / 10400, places=7)

    def test_rotation_equivariance(self):
        generator = torch.Generator().manual_seed(12)
        r, relative, own = [torch.randn(7, 3, generator=generator) for _ in range(3)]
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
        if torch.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        a, w = pure_pn_acceleration(r, relative, own)
        b, u = pure_pn_acceleration(r @ rotation.T, relative @ rotation.T, own @ rotation.T)
        self.assertTrue(torch.allclose(b, a @ rotation.T, atol=2e-6))
        self.assertTrue(torch.allclose(u, w @ rotation.T, atol=2e-6))

    def test_no_longitudinal_guidance_at_rest(self):
        zero = torch.zeros(2, 3)
        r = torch.tensor([[100.0, 20.0, 0.0], [-200.0, 40.0, 0.0]])
        heading = torch.tensor([[1.0, 0.0, 0.0]]).expand(2, -1)
        command, _ = pn_velocity_command(r, zero, zero, heading, 3.5, speed_hold=False)
        self.assertTrue(torch.equal(command, zero))
        command, diagnostic = pn_velocity_command(r, zero, zero, heading, 3.5)
        self.assertTrue(torch.equal(diagnostic["lateral"], zero))
        self.assertTrue(torch.allclose(command, 3.5 * heading))

    def test_speed_hold_has_no_range_or_closing_velocity_feedback(self):
        r = torch.tensor([[20.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
        own = torch.tensor([[2.0, 0.0, 0.0]]).expand(2, -1)
        target = torch.tensor([[-1.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        command, diagnostic = pn_velocity_command(r, target, own, own, 3.5)
        self.assertTrue(torch.equal(diagnostic["lateral"], torch.zeros_like(own)))
        self.assertTrue(torch.equal(command[0], command[1]))
        self.assertAlmostEqual(float(command[0, 0]), 3.5)

    def test_distance_regularization_is_finite(self):
        r = torch.zeros(3, 3)
        v = torch.ones(3, 3)
        a, omega = pure_pn_acceleration(r, -v, v)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(omega).all())
        with self.assertRaises(ValueError):
            pure_pn_acceleration(r, -v, v, navigation_constant=-1)

    def test_controller_uses_delayed_sample_without_oracle_state(self):
        # No vehicle, wind, mass, drag, or future-reference attributes exist here.
        env = SimpleNamespace(
            clock=1, delays=torch.tensor([1]), slots=torch.arange(1),
            readings=torch.tensor([[[1., 2., 3., 2., 0., 0.]], [[999., 999., 999., 99., 99., 99.]]]),
            profile={"velocity_gain": 2.0}, scale=torch.tensor([4., 4., 2.]),
            dt=.02,
        )
        p, v = observed_own_state(env)
        self.assertEqual(p.tolist(), [[1., 2., 3.]])
        experiment, _, _ = load_experiment(EXPERIMENT)
        a = make_command(env, None, None, "ppn_3", experiment,
                         torch.tensor([[101., 22., 3.]]), torch.tensor([3.5]),
                         torch.tensor([[1., 0., 0.]]),
                         PurePNVelocityGuidance(torch.tensor([[1., 0., 0.]]), 3.5))
        self.assertEqual(tuple(a.shape), (1, 3))
        self.assertTrue(torch.isfinite(a).all())

    def test_dynamic_tasks_rejected_before_reading_future_goal(self):
        course = SimpleNamespace(environment=lambda *a, **k: SimpleNamespace(task="time_indexed_route_tracking"))
        with self.assertRaisesRegex(ValueError, "static-waypoint"):
            rollout(course, None, 0, 1, 1, "ppn_3", {}, [], .2)

    def test_aligned_launch_changes_yaw_but_preserves_tilt(self):
        env = SimpleNamespace(n=2, vehicle=SimpleNamespace(
            pos=torch.zeros(2, 3), rot=torch.eye(3).repeat(2, 1, 1)))
        goals = torch.tensor([[100., 0., 0.], [0., 100., 0.]])
        apply_launch(env, goals, {"heading": "goal_aligned", "offset_deg": 15.}, 71)
        actual = env.vehicle.rot
        self.assertTrue(torch.allclose(actual.transpose(1, 2).bmm(actual), torch.eye(3).repeat(2, 1, 1), atol=1e-6))
        self.assertTrue(torch.equal(actual[:, 2, 2], torch.ones(2)))
        dot = (actual[:, :, 0] * torch.nn.functional.normalize(goals, dim=1)).sum(1)
        self.assertTrue(torch.allclose(dot, torch.full((2,), math.cos(math.radians(15))), atol=1e-6))


class ComparisonContractTests(unittest.TestCase):
    def test_registered_levels_and_heading_ablation(self):
        base, files, path = load_experiment(EXPERIMENT)
        aligned, _, aligned_path = load_experiment(EXPERIMENT.with_name("18_fixed_waypoint_pn_aligned.json"))
        self.assertEqual(path, aligned_path)
        for key in base.keys() - {"launch", "description"}:
            self.assertEqual(base[key], aligned[key])
        plan = yaml.safe_load(path.read_text())
        expected = [l["id"] for s in plan["stages"] for l in s["levels"] if l.get("task", s["task"]) == "fixed_rendezvous"]
        self.assertEqual(expected, base["levels"])
        self.assertEqual(len(files), 1)

    def test_mismatched_episode_pairs_rejected(self):
        rows = [{"seed": 1, "slot": 0, "success": False}]
        with self.assertRaises(ValueError):
            paired(rows, [{"seed": 2, "slot": 0, "success": False}])

    def test_resume_checks_initial_states_not_only_success_counts(self):
        row = {"seed": 1, "slot": 0, "success": True, "boundary_exit": False,
               "spacing_safety_stop": False, "arrival_time_s": 2.}
        record = {"initial_state_sha256": "same", "limits": {"tilt": 40}, "episodes": [row]}
        data = {"identity": {"checkpoint": "a"}, "level": {"id": "near"}, "seed": 1,
                "methods": {"student": copy.deepcopy(record), "ppn_3": copy.deepcopy(record)}}
        validate_round(data, data["identity"], data["level"], 1, 1, ["student", "ppn_3"])
        data["methods"]["ppn_3"]["initial_state_sha256"] = "different"
        with self.assertRaises(ValueError):
            validate_round(data, data["identity"], data["level"], 1, 1, ["student", "ppn_3"])


if __name__ == "__main__":
    unittest.main()
