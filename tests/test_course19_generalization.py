"""Protocol isolation and round checkpointing for the generalization fork."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_course19_generalization as study
from pursuit_rl.curriculum.native_runtime import native_api
from pursuit_rl.curriculum.task_conditioned import OBSERVATION_DIM, CourseFactory, load_experiment
from pursuit_rl.training.task_conditioned import model_configuration


class GeneralizationStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.native = native_api()
        api = cls.native.__enter__()
        experiment = load_experiment(ROOT / "configs/task_conditioned/19_dagger_ppo_65.yaml")
        curriculum = yaml.safe_load((ROOT / experiment["curriculum"]).read_text())
        cls.factory = CourseFactory(api, experiment, curriculum)
        cls.plan = yaml.safe_load(study.DEFAULT.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.native.__exit__(None, None, None)

    def test_protocol_pairs_nine_slots_and_keeps_combinations_for_evaluation(self):
        _, warm, schedules = study.index_protocol(self.factory, self.plan)
        self.assertEqual(len(warm), 7)
        self.assertEqual(len(schedules["ppo_diverse"]), 9)
        self.assertEqual(schedules["ppo_diverse"], schedules["ppo_rehearsal"])
        self.assertEqual(sum(a != b for a, b in zip(schedules["ppo_diverse"], schedules["ppo_calm"])), 4)
        invalid = deepcopy(self.plan)
        invalid["evaluation"]["groups"]["withheld_combinations"].append("moving_reference_curve")
        with self.assertRaisesRegex(ValueError, "withheld groups"):
            study.index_protocol(self.factory, invalid)

    def test_interrupted_arm_resumes_from_round_checkpoint(self):
        courses, _, _ = study.index_protocol(self.factory, self.plan)
        torch.manual_seed(12)
        config = model_configuration(self.factory.experiment)
        model = study.AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, config, device="cpu")
        training = {"rounds": 2, "environments_per_course": 2}
        with TemporaryDirectory() as directory:
            out = Path(directory)
            warm_file = out / "warm.pt"
            study.save_state(warm_file, model)
            warm = torch.load(warm_file, map_location="cpu", weights_only=True)
            options = ("ppo_calm", ("speed_straight_20",), warm, self.factory,
                       courses, training, 70_000_000, 8)
            expected = study.train_arm(out / "continuous.pt", *options)
            path = out / "resumed.pt"
            original = study.ppo_episode

            def interrupt_after_round(model, task, steps, smoke_steps):
                if path.exists():
                    raise RuntimeError("Interrupted after first completed round")
                return original(model, task, steps, smoke_steps=smoke_steps)

            with patch.object(study, "ppo_episode", side_effect=interrupt_after_round):
                with self.assertRaisesRegex(RuntimeError, "Interrupted"):
                    study.train_arm(path, *options)
            resumed = study.train_arm(path, *options)
            self.assertEqual(resumed["round_log"], expected["round_log"])
            for name, value in expected["model"].items():
                self.assertTrue(torch.equal(resumed["model"][name], value), name)
