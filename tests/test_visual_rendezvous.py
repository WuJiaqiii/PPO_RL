"""Contracts for visual detection input, CTBR control and the asymmetric critic."""

from pathlib import Path
import unittest

import torch
import yaml

from pursuit_rl.curriculum.controllers import baseline_for
from pursuit_rl.curriculum.native_runtime import native_api
from pursuit_rl.curriculum.task_conditioned import CourseFactory, load_experiment
from pursuit_rl.curriculum.visual_rendezvous import CRITIC_DIM, OBSERVATION_DIM
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.perception.monocular import (
    CameraIntrinsics,
    detection_features,
    world_to_body,
)
from pursuit_rl.simulation.rescue_control import action_to_ctbr
from pursuit_rl.training.task_conditioned import fit_imitation
from pursuit_rl.training.visual_rendezvous import (
    collect_dagger_visual,
    model_configuration,
    ppo_episode_visual,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/visual_rendezvous/20_visual_ctbr_12.yaml"
SMOOTH_CONFIG = ROOT / "configs/visual_rendezvous/21_visual_ctbr_16.yaml"
GOAL_CONFIG = ROOT / "configs/visual_rendezvous/22_goal_teacher_16.yaml"
GOAL_PRIV_CONFIG = ROOT / "configs/visual_rendezvous/23_goal_teacher_privileged_16.yaml"
BC_ONLY_CONFIG = ROOT / "configs/visual_rendezvous/25_goal_bc_only_16.yaml"
BC_NORM_OFF_CONFIG = ROOT / "configs/visual_rendezvous/27_goal_bc_only_norm_off_16.yaml"


class VisualRendezvousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.native = native_api()
        cls.api = cls.native.__enter__()
        cls.config = load_experiment(CONFIG)
        cls.curriculum = yaml.safe_load(
            (ROOT / cls.config["curriculum"]).read_text()
        )

    @classmethod
    def tearDownClass(cls):
        cls.native.__exit__(None, None, None)

    def factory(self):
        return CourseFactory(
            self.api, self.config, self.curriculum, "cpu"
        )

    def test_course_filter_selects_fixed_and_moving_rendezvous(self):
        factory = self.factory()
        self.assertEqual(len(factory.courses), 12)
        self.assertEqual(
            [c.task for c in factory.courses].count("fixed_rendezvous"), 6
        )
        self.assertEqual(
            [c.task for c in factory.courses].count("moving_rendezvous"), 6
        )
        self.assertEqual([c.index for c in factory.courses], list(range(12)))

    def test_teacher_experiment_configs(self):
        goal = load_experiment(GOAL_CONFIG)
        privileged = load_experiment(GOAL_PRIV_CONFIG)
        bc_only = load_experiment(BC_ONLY_CONFIG)
        norm_off = load_experiment(BC_NORM_OFF_CONFIG)
        self.assertFalse(goal["teacher"]["visual"])
        self.assertFalse(goal["teacher"]["privileged"])
        self.assertTrue(privileged["teacher"]["privileged"])
        self.assertEqual(goal["training"]["mode"], "dagger_ppo")
        self.assertTrue(goal["training"]["bc_require_target"])
        self.assertEqual(bc_only["training"]["mode"], "bc_only")
        self.assertEqual(bc_only["training"]["critic_pretrain_episodes"], 0)
        self.assertTrue(bc_only["training"]["bc_require_target"])
        self.assertFalse(norm_off["visual"]["normalize_observations"])

    def test_smoothed_curriculum_has_sixteen_courses(self):
        config = load_experiment(SMOOTH_CONFIG)
        curriculum = yaml.safe_load((ROOT / config["curriculum"]).read_text())
        factory = CourseFactory(self.api, config, curriculum, "cpu")
        names = [course.name for course in factory.courses]
        self.assertEqual(len(factory.courses), 16)
        self.assertEqual(
            [course.task for course in factory.courses].count("fixed_rendezvous"), 8
        )
        self.assertEqual(
            [course.task for course in factory.courses].count("moving_rendezvous"), 8
        )
        self.assertIn("rendezvous_near_medium_calm", names)
        self.assertIn("rendezvous_medium_far_calm", names)
        self.assertIn("capture_straight_05", names)
        self.assertIn("capture_straight_15", names)
        self.assertEqual(
            config["rewards"]["common"]["failure_remaining_cap_s"], 20.0
        )
        self.assertEqual(config["rewards"]["common"]["reward_scale"], 0.1)
        self.assertTrue(config["visual"]["normalize_observations"])
        self.assertEqual(config["training"]["bc_pretrain_rounds"], 3)
        self.assertEqual(
            config["training"]["critic_pretrain_episodes"], 16
        )

    def test_failure_cost_is_capped_and_scaled(self):
        config = load_experiment(SMOOTH_CONFIG)
        curriculum = yaml.safe_load((ROOT / config["curriculum"]).read_text())
        factory = CourseFactory(self.api, config, curriculum, "cpu")
        task = factory.make(0, 2, 17_000_000)
        zeros = torch.zeros(2, 4)
        live = torch.ones(2, dtype=torch.bool)
        done = live.clone()
        failed = live.clone()
        hit = torch.zeros(2, dtype=torch.bool)
        reward, parts = task.reward_state.step(
            zeros, zeros, live, done, failed, hit
        )
        # 20 base + 1.0/s * cap 20 s = 40, then reward_scale=0.1.
        self.assertAlmostEqual(float(parts["terminal"][0]), -40.0, places=5)
        self.assertAlmostEqual(
            float(reward[0]), float(sum(parts.values())[0]) * 0.1, places=5
        )

    def test_normalized_observations_are_finite(self):
        config = load_experiment(SMOOTH_CONFIG)
        curriculum = yaml.safe_load((ROOT / config["curriculum"]).read_text())
        factory = CourseFactory(self.api, config, curriculum, "cpu")
        for index in (0, 8):
            task = factory.make(index, 2, 16_000_000 + index)
            observation = task.observe()
            critic = task.critic_observe()
            self.assertEqual(observation.shape, (2, OBSERVATION_DIM))
            self.assertEqual(critic.shape, (2, CRITIC_DIM))
            self.assertTrue(torch.isfinite(observation).all())
            self.assertTrue(torch.isfinite(critic).all())
            self.assertLessEqual(float(observation.abs().max()), 10.0)

    def test_observation_and_action_contracts(self):
        factory = self.factory()
        for index in (0, 6):
            task = factory.make(index, 2, 11_000_000 + index)
            self.assertEqual(task.observe().shape, (2, OBSERVATION_DIM))
            self.assertEqual(task.critic_observe().shape, (2, CRITIC_DIM))
            self.assertEqual(task.visual_pd().shape, (2, 4))
            controller = baseline_for(
                task, "goal_pd", factory.experiment["baselines"]
            )
            velocity = controller(task)
            self.assertEqual(velocity.shape, (2, 3))
            action = action_to_ctbr(task.native.plant, velocity, task.native.profile)
            self.assertEqual(action.shape, (2, 4))
            self.assertTrue(torch.isfinite(action).all())

    def test_detection_geometry_and_size_cue(self):
        camera = CameraIntrinsics(640, 480, 420.0, 420.0, 320.0, 240.0)
        body = torch.tensor(
            [[10.0, 0.0, 0.0], [100.0, 0.0, 0.0], [-10.0, 0.0, 0.0]]
        )
        features, valid = detection_features(camera, body, 2.0)
        self.assertEqual(valid.tolist(), [True, True, False])
        self.assertAlmostEqual(float(features[0, 3]), 1.0)
        self.assertGreater(float(features[0, 2]), float(features[1, 2]))
        self.assertEqual(features[2].abs().sum().item(), 0.0)
        rotation = torch.eye(3).repeat(3, 1, 1)
        self.assertTrue(
            torch.equal(world_to_body(body, rotation), body)
        )

    def test_actor_has_no_direct_target_state_but_critic_does(self):
        factory = self.factory()
        task = factory.make(0, 2, 12_000_000)
        zeros = torch.zeros(2, 4)
        task._detect = lambda: (zeros, torch.zeros(2, dtype=torch.bool))
        task.history = zeros[:, None, :].repeat(1, task.history_length, 1)
        actor_before = task.observe().clone()
        critic_before = task.critic_observe().clone()
        task.native.pos[-1] += 100.0
        self.assertTrue(torch.equal(actor_before, task.observe()))
        self.assertFalse(torch.equal(critic_before, task.critic_observe()))

    def test_ctbr_step_uses_the_archived_plant(self):
        factory = self.factory()
        task = factory.make(0, 2, 13_000_000)
        task.native.steps = 8
        self.assertEqual(task.native.clock, 0)
        task.step(torch.zeros(2, 4))
        self.assertEqual(task.native.clock, 1)
        self.assertTrue(torch.equal(task.last_action, torch.zeros(2, 4)))
        self.assertLess(float(task.native.vehicle.vel.norm()), 1.0)

    def test_smoke_dagger_and_ppo_run_with_four_channel_actions(self):
        factory = self.factory()
        task = factory.make(0, 2, 14_000_000)
        task.native.steps = 8
        model = AsymmetricPPO(
            OBSERVATION_DIM,
            CRITIC_DIM,
            model_configuration(factory.experiment),
            device="cpu",
        )
        observations, labels, record = collect_dagger_visual(
            model,
            task,
            factory.experiment["teacher"],
            0.5,
            2,
            32,
            smoke_steps=8,
        )
        self.assertEqual(labels.shape[1], 4)
        self.assertGreater(len(labels), 0)
        training = dict(
            factory.experiment["training"],
            imitation_updates=1,
            imitation_batch_size=8,
        )
        from pursuit_rl.training.task_conditioned import DAggerReplay

        replay = DAggerReplay(64)
        replay.add(0, observations, labels)
        fit = fit_imitation(model, replay, 0, training, 1)
        self.assertEqual(fit["updates"], 1)
        task = factory.make(0, 2, 15_000_000)
        task.native.steps = 8
        before = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        outcome = ppo_episode_visual(model, task, 4, smoke_steps=8)
        self.assertEqual(outcome["updates"], 2)
        self.assertTrue(
            any(
                not torch.equal(before[key], value)
                for key, value in model.state_dict().items()
                if key.startswith("critic.")
            )
        )


if __name__ == "__main__":
    unittest.main()
