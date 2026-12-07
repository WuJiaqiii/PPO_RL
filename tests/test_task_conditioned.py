"""Task semantics, information boundaries, PPO terminals and exact resume checks."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_task_conditioned_curriculum import DEFAULT
from pursuit_rl.curriculum.native_runtime import native_api
from pursuit_rl.curriculum.controllers import PDController, PDRole, baseline_for, teacher_for
from pursuit_rl.curriculum.rewards import distance_potential
from pursuit_rl.curriculum.task_conditioned import CourseFactory, OBSERVATION_DIM, load_experiment, validate_experiment
from pursuit_rl.evaluation.pairing import match_episode_rows
from pursuit_rl.learning.buffers import TensorRolloutBuffer
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.training.task_conditioned import evaluate_method, model_configuration, ppo_episode, train


class PureContracts(unittest.TestCase):
    def test_native_api_cleans_up_between_invocations(self):
        prior_path = sys.path.copy()
        prior_module = sys.modules.get("cooperative_curriculum")

        with native_api() as first:
            first_path = Path(first.__file__)
            self.assertTrue(first_path.is_file())
        self.assertFalse(first_path.exists())
        self.assertEqual(sys.path, prior_path)
        self.assertIs(sys.modules.get("cooperative_curriculum"), prior_module)

        with native_api() as second:
            self.assertIsNot(second, first)
            self.assertTrue(Path(second.__file__).is_file())
        self.assertEqual(sys.path, prior_path)
        self.assertIs(sys.modules.get("cooperative_curriculum"), prior_module)

    def test_episode_pairing_uses_unique_seed_and_slot(self):
        first = {"seed": 11, "slot": 0, "success": True}
        second = {"seed": 11, "slot": 1, "success": False}
        self.assertEqual(match_episode_rows([first, second], [second, first]),
                         [(first, first), (second, second)])
        with self.assertRaisesRegex(ValueError, "unique episode identifiers"):
            match_episode_rows([first, first], [first, second])
        with self.assertRaisesRegex(ValueError, "unique episode identifiers"):
            match_episode_rows([first], [second])

    def test_baseline_cannot_be_privileged(self):
        with self.assertRaisesRegex(ValueError, "restricted"):
            PDRole("baseline", "route_pd", privileged=True)

    def test_unprivileged_baseline_needs_no_vehicle_wind_or_drag(self):
        env = SimpleNamespace(
            clock=0, delays=torch.zeros(1, dtype=torch.long), slots=torch.arange(1),
            readings=torch.zeros(1, 1, 6), pos=torch.tensor([[[1., 0., 0.]]]),
            vel=torch.zeros(1, 1, 3), acc=torch.zeros(1, 1, 3),
            profile={"velocity_gain": 2.}, scale=torch.tensor([4., 4., 2.]),
        )
        task = SimpleNamespace(native=env, family="track")
        result = PDController(PDRole("baseline", "route_pd"))(task)
        self.assertAlmostEqual(float(result[0, 0]), 1.15 / 2 / 4)

    def test_terminal_potential_telescopes_with_same_discount(self):
        config = load_experiment(DEFAULT)["rewards"]["reach"]
        phi = distance_potential(torch.tensor([200., 100., 10.]), config).double()
        gamma = .97
        following = torch.cat((phi[1:], torch.zeros(1, dtype=torch.float64)))
        shaping = gamma * following - phi
        discounted = sum(gamma**t * shaping[t] for t in range(len(phi)))
        self.assertAlmostEqual(float(discounted), -float(phi[0]), places=12)

    def test_sampling_cut_bootstraps_but_true_deadline_does_not(self):
        buffer = TensorRolloutBuffer(1, 2, 1, 1, "cpu", diagnostics={"enabled": False})
        buffer.values[:] = 2
        buffer.next_values[:] = 10
        buffer.reward[:] = 1
        buffer.terminated[0] = torch.tensor([False, True])
        buffer.compute_gae(.9, .95)
        self.assertTrue(torch.allclose(buffer.returns[0], torch.tensor([10., 1.])))

    def test_split_overlap_rejected(self):
        config = load_experiment(DEFAULT)
        curriculum = yaml.safe_load((ROOT / config["curriculum"]).read_text())
        config["evaluation"]["holdout"]["seeds"] = config["evaluation"]["development"]["seeds"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_experiment(config, curriculum)


class SimulatorIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.context = native_api()
        cls.api = cls.context.__enter__()
        cls.config = load_experiment(DEFAULT.with_name("19_dagger_ppo_65.yaml"))
        cls.plan = yaml.safe_load((ROOT / cls.config["curriculum"]).read_text())

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def factory(self, config=None, device="cpu"):
        return CourseFactory(self.api, deepcopy(config or self.config), deepcopy(self.plan), device)

    def test_all_courses_and_teacher_actions_are_valid(self):
        factory = self.factory()
        self.assertEqual(len(factory.courses), 65)
        self.assertEqual([sum(c.family == f for c in factory.courses) for f in ("follow", "reach", "track")], [17, 12, 36])
        for course in factory.courses:
            task = factory.make(course.index, 2, 91_000_000 + course.index)
            self.assertEqual(task.observe().shape, (2, OBSERVATION_DIM))
            self.assertTrue(teacher_for(task, self.config["teacher"])(task).isfinite().all())
            if course.initial_separation_m:
                separation = (task.goal_state()[0] - task.native.vehicle.pos).norm(dim=1)
                self.assertTrue((separation >= course.initial_separation_m[0] - .001).all())
                self.assertTrue((separation <= course.initial_separation_m[1] + .001).all())
                self.assertTrue((task.native.vehicle.pos[:, :2].abs() < task.native.boundary).all())

    def test_observation_and_baseline_ignore_true_own_state_and_future_route(self):
        task = self.factory().make(23, 2, 91_100_000)
        obs = task.observe().clone()
        controller = baseline_for(task, "route_pd", self.config["baselines"])
        action = controller(task).clone()
        task.native.vehicle.pos += 100
        task.native.vehicle.vel += 50
        task.native.wind += 200
        task.native.pos[1:] += 1000
        self.assertTrue(torch.equal(task.observe(), obs))
        self.assertTrue(torch.equal(controller(task), action))

    def test_follow_reward_prefers_safe_spacing_over_closing_to_marker(self):
        factory = self.factory()
        task = factory.make(0, 2, 91_200_000)
        env = task.native
        env.vehicle.pos[0] = env.pos[0, 0]
        env.vehicle.pos[1] = env.marker[0, 1]
        env.vehicle.vel[:] = env.vel[0]
        task.reward_state.settings = dict(task.reward_state.settings, potential_weight=0)
        action = torch.zeros(2, 3)
        live = torch.ones(2, dtype=torch.bool)
        empty = torch.zeros_like(live)
        reward, components = task.reward_state.step(action, action, live, empty, empty, empty)
        self.assertGreater(float(reward[0]), float(reward[1]))
        self.assertEqual(float(components["time"].sum()), 0)

    def test_continuous_tracking_does_not_end_at_first_small_error(self):
        task = self.factory().make(23, 2, 91_300_000)
        task.native.vehicle.pos[:] = task.native.pos[0]
        action = teacher_for(task, self.config["teacher"])(task)
        _, done, _, _ = task.step(action)
        self.assertFalse(done.any())
        self.assertTrue(task.native.active.all())

    def test_reach_segment_entry_is_rewarded_once(self):
        task = self.factory().make(17, 1, 91_400_000)
        env = task.native
        goal = task.goal_state()[0].clone()
        env.vehicle.pos[:] = goal + torch.tensor([[-2., 0., 0.]])
        def crossing(_):
            env.vehicle.pos[:] = goal + torch.tensor([[2., 0., 0.]])
            env.clock += 1
        env.step = crossing
        reward, done, live, components = task.step(torch.zeros(1, 3))
        self.assertTrue(done[0])
        self.assertEqual(float(components["terminal"][0]), self.config["rewards"]["reach"]["success_bonus"])
        self.assertTrue(task.cases()[0]["success"])
        _, _, live, components = task.step(torch.zeros(1, 3))
        self.assertFalse(live.any())
        self.assertEqual(float(components["terminal"][0]), 0)

    def test_ppo_persists_environment_over_segment_updates(self):
        task = self.factory().make(0, 2, 91_500_000)
        task.native.steps = 10  # A short finite task solely for integration QA.
        model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, model_configuration(self.config))
        before = {k: v.clone() for k, v in model.state_dict().items()}
        result = ppo_episode(model, task, 4)
        self.assertEqual(result["updates"], 3)
        self.assertEqual(result["episode_steps"], 10)
        self.assertEqual(result["terminal_events"], 2)
        self.assertEqual(result["transitions"], 20)
        self.assertFalse(result["sample_cut_only"])
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.state_dict().items() if k.startswith("actor.")))
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.state_dict().items() if k.startswith("critic.")))

    def test_resume_matches_uninterrupted_parameters(self):
        config = deepcopy(self.config)
        config["training"].update(parallel_envs=2, retention_envs=1, imitation_updates=2,
            minimum_imitation_updates=2, imitation_batch_size=4, max_rounds_per_level=1,
            check_every_rounds=1, rollout_steps=4)
        config["evaluation"]["consecutive_passing_checks"] = 1
        factory = self.factory(config)
        make = factory.make
        def short_make(*args, **kwargs):
            task = make(*args, **kwargs)
            task.native.steps = 8
            return task
        factory.make = short_make
        score = {"success_rate": 1., "boundary_exits": 0, "spacing_safety_stops": 0, "envelope_stops": 0}
        identity = {"test": "resume-exact"}
        with TemporaryDirectory() as directory, patch("pursuit_rl.training.task_conditioned.development", return_value=score):
            first, whole = Path(directory) / "first", Path(directory) / "whole"
            train(factory, first, identity, 71, through_level=1)
            train(factory, first, identity, 71, resume=True, through_level=2)
            train(factory, whole, identity, 71, through_level=2)
            a = torch.load(first / "last.pt", weights_only=True)
            b = torch.load(whole / "last.pt", weights_only=True)
            self.assertEqual(a["progress"]["passed"], [0, 1])
            self.assertEqual(a["progress"]["scenario_counter"], b["progress"]["scenario_counter"])
            self.assertTrue(all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"]))

    def test_follow_scoring_before_warmup_uses_the_simulation_device(self):
        task = self.factory().make(1, 2, 5351101, holdout=True)
        self.assertEqual(task.course.name, "line_sustained_calm")
        action = torch.zeros(2, 3)
        for _ in range(8):
            task.step(action)
        self.assertFalse(task.native.errors_by_tick)
        # A CPU simulator with a non-CPU default catches implicit allocation
        # even on machines without an NVIDIA GPU.
        with torch.device("meta"):
            rows = task.cases()
        self.assertEqual([row["path_error_p95_m"] for row in rows], [1000.0, 1000.0])
        self.assertFalse(any(row["success"] for row in rows))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware unavailable")
    def test_cuda_simulation_observation_and_ppo(self):
        factory = self.factory(device="cuda")
        task = factory.make(23, 2, 91_600_000)
        task.native.steps = 8
        self.assertEqual(task.native.vehicle.pos.device.type, "cuda")
        model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, model_configuration(self.config), device="cuda")
        result = ppo_episode(model, task, 4)
        self.assertEqual(result["transitions"], 16)

        scored = evaluate_method(factory, model, 1, 5351101, 2, "student", smoke_steps=8)
        self.assertFalse(scored["complete_episodes"])
        self.assertEqual(scored["summary"]["median_path_error_p95_m"], 1000.0)
        self.assertEqual(scored["summary"]["successes"], 0)


if __name__ == "__main__":
    unittest.main()
