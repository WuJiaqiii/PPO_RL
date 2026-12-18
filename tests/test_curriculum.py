import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from follow.config import load, validate
from follow.curriculum import advance, sample
from follow.tasks import Mission, TASKS
from follow.train import main

ROOT = Path(__file__).resolve().parents[1] / "configs"
CONFIG = ROOT / "training/curriculum.yaml"


class Courses(unittest.TestCase):
    def test_presets(self):
        for folder in ("training", "experiments"):
            for f in (ROOT / folder).glob("*.yaml"):
                validate(load(f))
        c = load(CONFIG)
        self.assertEqual(c["courses"][-1]["bbox"]["mode"], "episode")
        c["courses"][1]["speed"] = [1, 0]
        with self.assertRaises(ValueError):
            validate(c)

    def test_bad_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "a.yaml"
            for data in ("extends: a.yaml", "test: 1\ntest: 2", "x: !!python/tuple []"):
                f.write_text(data)
                import yaml

                with self.assertRaises((ValueError, yaml.YAMLError)):
                    load(f)

    def test_sampling(self):
        c = load(CONFIG)
        env = sample(c, 7, 0.3, "cpu", 123)
        self.assertEqual((env.ids < 7).sum(), 77)
        self.assertTrue((env.width[77:] > 0).all())
        self.assertTrue((env.width[env.ids < 6] == 0).all())
        self.assertTrue((env.speed[77:] != 1).any())
        self.assertTrue(
            torch.equal(
                env.motion[env.ids < 3], torch.zeros_like(env.motion[env.ids < 3])
            )
        )
        self.assertTrue(
            (env.observe()[env.ids < 2, :3] == (env.u.pos - env.ref)[env.ids < 2]).all()
        )

    def test_promotion(self):
        c = load(CONFIG)
        state = dict(baseline={"C01": 1.0}, step=20, streak=2, ratio=0.3)
        scores = {"C01": dict(success=0.75), "C02": dict(success=1.0, rmse=0.1)}
        self.assertFalse(advance(c, 1, state, scores)[0])
        self.assertEqual(state["ratio"], 0.4)
        self.assertEqual(state["streak"], 0)
        scores["C01"]["success"] = 1.0
        self.assertEqual(
            [advance(c, 1, state, scores)[0] for _ in range(3)], [False, False, True]
        )

    def test_subset(self):
        one = Mission(["T08"], 8, "cpu", 71, False)
        all_tasks = Mission(list(TASKS), 8, "cpu", 71, False)
        torch.testing.assert_close(one.u.pos, all_tasks.u.pos[-8:])
        torch.testing.assert_close(one.path, all_tasks.path[: len(one.path), -8:])

    def test_blocked(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            c = load(CONFIG)
            stage = c["courses"][0]
            stage["training"].update(min_updates=1, max_updates=1)
            stage["promotion"].update(consecutive=1, success_rate=1, tolerance_m=0.001)
            (base / "one.yaml").write_text(yaml.safe_dump(stage))
            c.update(courses=["one.yaml"], envs=4, seeds=[1], horizon=4, epochs=1)
            c["validation"].update(every=1, n=4, steps=4, warmup=0)
            (base / "train.yaml").write_text(yaml.safe_dump(c))
            for budget, args in [(1, []), (2, ["--resume", "--extra-updates", "1"])]:
                with patch(
                    "sys.argv",
                    [
                        "train",
                        "--config",
                        str(base / "train.yaml"),
                        "--out",
                        str(base / "out"),
                        *args,
                    ],
                ):
                    with self.assertRaises(SystemExit) as exc:
                        main()
                self.assertEqual(exc.exception.code, 2)
                folder = base / "out/seed_1"
                status = json.loads((folder / "status.json").read_text())
                self.assertEqual(
                    (status["step"], status["status"]), (budget, "blocked")
                )
                self.assertTrue((folder / "C01/best.pt").exists())
                self.assertFalse((folder / "C01/passed.pt").exists())

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:

            def run(name, *args):
                with patch(
                    "sys.argv",
                    [
                        "train",
                        "--config",
                        str(CONFIG),
                        "--smoke",
                        "--out",
                        str(Path(tmp) / name),
                        *args,
                    ],
                ):
                    main()

            run("part", "--through-level", "C03")
            run("part", "--resume")
            run("whole")

            def read(name):
                return torch.load(
                    Path(tmp) / name / "seed_901/latest.pt", weights_only=True
                )

            a, b = read("part"), read("whole")
            self.assertEqual(a["state"], b["state"])
            self.assertEqual(len(a["state"]["matrix"]), 36)
            for k, v in a["model"].items():
                self.assertTrue(torch.equal(v, b["model"][k]))
            with self.assertRaises(SystemExit):
                run("part", "--resume", "--start-level", "C02")
