import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from pursuit_rl.config.challenge import assert_transfer_compatible
from pursuit_rl.config.rescue import load_rescue_profile
from pursuit_rl.learning.rescue_checkpoint import CHECKPOINT_SCHEMA, read_checkpoint
from pursuit_rl.simulation.rescue_environment import RescueBatch


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/rescue"


class VelocityWorkflowTests(unittest.TestCase):
    def run_script(self, script, *args):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_curriculum_profiles_and_design(self):
        plan = json.loads((CONFIGS / "plan.json").read_text())
        self.assertEqual(len(plan["phases"]), 9)
        for phase in plan["phases"]:
            cfg, profile = load_rescue_profile(CONFIGS / phase["profile"], device="cpu")
            self.assertEqual(cfg["curriculum"][0]["success_radius"], 2.0)
            self.assertEqual(profile["action_mode"], "velocity")
            self.assertTrue(profile["require_init_checkpoint"])
        output = self.run_script("validate_flight_curriculum.py")
        self.assertIn("Validated 14 stages and 28 difficulty levels", output)

    def test_precision_curriculum_changes_only_capture_radius(self):
        baseline, baseline_profile = load_rescue_profile(
            CONFIGS / "velocity_50hz_2m.json", device="cpu"
        )
        plan = json.loads((CONFIGS / "precision_plan.json").read_text())
        self.assertEqual(plan["schema"], "pursuit-curriculum-plan-v1")
        self.assertEqual(
            [phase["name"] for phase in plan["phases"]],
            ["precision_100cm", "precision_075cm", "precision_050cm"],
        )
        parent = baseline, baseline_profile
        for phase, radius in zip(plan["phases"], (1.0, 0.75, 0.5)):
            with self.subTest(phase=phase["name"]):
                cfg, profile = load_rescue_profile(
                    CONFIGS / phase["profile"], device="cpu"
                )
                expected = copy.deepcopy(baseline)
                expected["curriculum"][0]["success_radius"] = radius
                self.assertEqual(cfg, expected)
                self.assertTrue(profile["require_init_checkpoint"])
                self.assertEqual(
                    (profile["bc_updates"], profile["dagger_rounds"]), (0, 0)
                )
                assert_transfer_compatible(*parent, cfg, profile)
                parent = cfg, profile

    def test_deadline_is_a_finite_terminal(self):
        cfg, profile = load_rescue_profile(
            CONFIGS / "velocity_50hz_2m.json", device="cpu"
        )
        cfg["curriculum"][0].update(time=0.003, distance=[20.0, 20.0], speed=[0.0, 0.0])
        env = RescueBatch(cfg, profile, n=2, seed=42)
        (actor, critic), _, terminated, truncated, records = env.step(torch.zeros(2, 3))
        self.assertEqual((actor.shape[-1], critic.shape[-1]), (35, 43))
        self.assertTrue(bool(terminated.all()))
        self.assertFalse(bool(truncated.any()))
        self.assertEqual(
            [record["reason"] for record in records], ["timeout", "timeout"]
        )
        for record in records:
            self.assertAlmostEqual(record["time"], 0.003, places=6)

    def test_train_evaluate_resume_and_transfer(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / "base.yaml"
            base.write_text(
                json.dumps(
                    {
                        "extends": str(CONFIGS / "s0_capture2m.yaml"),
                        "stages": {"stage0": {"time": 0.02, "distance": [10, 10]}},
                    }
                ),
                encoding="utf-8",
            )
            profile = root / "profile.json"
            settings = {
                "base_config": "base.yaml",
                "decision_interval_steps": 2,
                "num_envs": 2,
                "bc_samples": 4,
                "bc_stride_physics_steps": 2,
                "bc_updates": 1,
                "dagger_samples": 4,
                "dagger_rounds": 1,
                "dagger_updates": 1,
                "bc_min_success": 0.0,
                "hidden_actor": [8],
                "hidden_critic": [8],
                "critic_mc_episodes": 2,
                "critic_pretrain_updates": 1,
                "critic_reanchor_updates": 0,
                "rollout_decisions": 4,
                "ppo_epochs": 1,
                "ppo_batch_size": 8,
                "validation_episodes": 2,
                "validation_every_physics_steps": 16,
            }
            profile.write_text(json.dumps(settings), encoding="utf-8")
            run = root / "run"
            common = ("--profile", profile, "--device", "cpu", "--out", run)
            self.run_script("rescue.py", "train", *common, "--physics-steps", 16)
            checkpoint = run / "checkpoints/latest.pt"
            saved = read_checkpoint(checkpoint)
            self.assertEqual(saved["schema"], CHECKPOINT_SCHEMA)
            self.assertEqual(saved["progress"]["bc_updates"], 2)
            self.assertEqual(saved["progress"]["ppo_updates"], 1)
            evaluation = root / "evaluation.json"
            self.run_script(
                "rescue.py",
                "evaluate",
                "--checkpoint",
                checkpoint,
                "--device",
                "cpu",
                "--episodes",
                2,
                "--out",
                evaluation,
            )
            report = json.loads(evaluation.read_text())
            self.assertEqual(report["failures"], {"timeout": 2})
            self.run_script(
                "rescue.py",
                "train",
                *common,
                "--physics-steps",
                32,
                "--resume",
                checkpoint,
            )
            self.assertEqual(read_checkpoint(checkpoint)["progress"]["ppo_updates"], 2)
            settings.update(require_init_checkpoint=True, bc_updates=0, dagger_rounds=0)
            transfer_profile = root / "transfer.json"
            transfer_profile.write_text(json.dumps(settings), encoding="utf-8")
            transfer = root / "transfer"
            self.run_script(
                "rescue.py",
                "train",
                "--profile",
                transfer_profile,
                "--device",
                "cpu",
                "--init-from",
                checkpoint,
                "--physics-steps",
                0,
                "--out",
                transfer,
            )
            transferred = read_checkpoint(transfer / "checkpoints/latest.pt")
            self.assertEqual(transferred["origin"], "transfer_initial")
            self.assertEqual(transferred["progress"]["ppo_updates"], 0)
            challenge = root / "challenge"
            self.run_script(
                "challenge.py",
                "--checkpoint",
                checkpoint,
                "--device",
                "cpu",
                "--scenarios",
                "training_task",
                "--episodes",
                2,
                "--seeds",
                42,
                "--out",
                challenge,
            )
            self.assertTrue((challenge / "summary.json").is_file())

    def test_old_checkpoint_format_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "old.pt"
            torch.save({"schema": "pursuit-rescue-checkpoint-v1"}, path)
            with self.assertRaisesRegex(ValueError, CHECKPOINT_SCHEMA):
                read_checkpoint(path)
            profile = root / "old.json"
            profile.write_text(
                json.dumps({"action_mode": "ctbr", "base_config": "old.yaml"})
            )
            with self.assertRaisesRegex(ValueError, "action encoding"):
                load_rescue_profile(profile, device="cpu")
