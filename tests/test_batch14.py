import copy, csv, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import torch
from follow.batch14 import check, stage, plan, adapt, start_model, select, main, GROUPS
from follow.ablate import optimize
from follow.config import load
from follow.ppo import Policy
from follow.features import restore
from follow.compare import main as compare


class Batch14(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.c = load("configs/ablation/b14.yaml")
        self.init = dict(
            model=Policy("feedback").state_dict(), course="C07", smoke=False
        )

    def test_real_validation_of_f_models(self):
        from follow.ablate import measure

        cfg = load("configs/ablation/b14_check.yaml")
        courses = load("configs/training/curriculum.yaml")["courses"]
        for tag in GROUPS["F"]:
            with self.subTest(tag=tag):
                model = start_model(tag, 901, None)
                actual = measure(model, cfg, courses, "cpu", 99100001)
                restored = restore(dict(model=model.state_dict()))
                self.assertEqual(actual, measure(restored, cfg, courses, "cpu", 99100001))
                self.assertEqual(len(actual), 8)

    def test_resume_allowlist(self):
        from follow.batch14 import compatible

        patch = json.loads(Path("configs/ablation/b14_resume.json").read_text())
        old = {name: pair["before"] for name, pair in patch.items()}
        new = {name: pair["after"] for name, pair in patch.items()}
        saved = dict(code=old, device="cuda", tag="R7")
        current = dict(saved, code=new)
        self.assertTrue(compatible(saved, current))
        self.assertTrue(compatible(current, current))
        self.assertFalse(compatible(saved, dict(current, tag="R1")))
        self.assertFalse(compatible(saved, dict(current, device="cpu")))
        self.assertFalse(compatible(saved, dict(current, code=dict(new, other="x"))))
        self.assertFalse(compatible(saved, dict(current, code={**new, "ablate.py": "x"})))

    def test_budget(self):
        check(self.c)
        self.assertEqual(
            [plan(t, None, self.c)["steps"] for t in GROUPS["R"]],
            [0, 1, 1, 2, 4, 10, 20, 152],
        )
        self.assertEqual(
            [stage(self.c, "F4", i) for i in [0, 15, 16, 140, 141, 170]],
            [0, 0, 1, 6, 7, 7],
        )
        self.assertEqual(adapt(self.c, 0.1), 40.0)
        self.assertRaises(ValueError, check, dict(self.c, warmup=600))

    def test_equal_single_step(self):
        a = start_model("R1", 901, self.init)
        b = copy.deepcopy(a)
        obs = torch.randn(128, 13)
        d = a.dist(obs)
        z = d.sample()
        batch = [
            obs,
            torch.randn(128, 2),
            z,
            d.log_prob(z).sum(1).detach(),
            torch.randn(128),
            torch.randn(128),
        ]
        for model, method in [(a, "a2c"), (b, "ppo")]:
            metrics = optimize(
                model,
                model,
                torch.optim.Adam(model.parameters(), lr=3e-5),
                batch,
                dict(self.c, **plan("R2", None, self.c)),
                method,
                torch.zeros(128, dtype=torch.bool),
            )
            self.assertEqual(metrics["gradient_steps"], 1)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-8)

    def test_protection(self):
        x = torch.randn(8, 13)
        for arm in ["P3", "P4"]:
            m = start_model(arm, 901, self.init)
            self.assertFalse(m.linear.weight.requires_grad)
            torch.testing.assert_close(m(x), restore(self.init)(x))
            if arm == "P4":
                self.assertFalse(m.actor[0].weight.requires_grad)
                self.assertTrue(m.residual[-1].weight.requires_grad)
                torch.testing.assert_close(
                    m(x), restore(dict(model=m.state_dict(), residual=True))(x)
                )

    def test_synthetic_runner(self):
        # No simulator experiments. Use synthetic tensors and fixed metrics to test orchestration.
        def collect(env, model, h):
            o = torch.randn(8 * h, 13)
            d = model.dist(o)
            z = d.sample()
            return (
                [
                    o,
                    torch.zeros(len(o), 2),
                    z,
                    d.log_prob(z).sum(1).detach(),
                    torch.randn(len(o)),
                    torch.randn(len(o)),
                ],
                0.0,
                0,
            )

        def measure(*args):
            return [
                dict(
                    course=f"C{i:02}",
                    success=0.8,
                    rmse=0.25,
                    exit=0.0,
                    dx=0.0,
                    dy=0.0,
                    dz=0.0,
                )
                for i in range(1, 9)
            ]

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "seed_901/C07"
            src.mkdir(parents=True)
            torch.save(self.init, src / "passed.pt")
            out = Path(tmp) / "results"
            with patch("follow.batch14.collect", collect), patch(
                "follow.batch14.measure", measure
            ), patch(
                "follow.batch14.sample",
                return_value=SimpleNamespace(ids=torch.arange(8)),
            ), patch(
                "sys.argv",
                [
                    "train",
                    "--device",
                    "cpu",
                    "--source",
                    tmp,
                    "--out",
                    str(out),
                    "--check",
                ],
            ), patch(
                "builtins.print"
            ):
                main()
                data = (out / "summary.csv").read_bytes()
                main()
                self.assertEqual((out / "summary.csv").read_bytes(), data)
            self.assertEqual(len(data.splitlines()), 43)
            self.assertEqual(select(out, [901])[0], "R2")
            with patch("sys.argv", ["compare", str(out)]):
                compare()
            self.assertTrue((out / "paired.csv").is_file())
            ck = torch.load(out / "seed_901/P5/state.pt", weights_only=True)
            self.assertEqual(ck["rollbacks"], 1)
            self.assertEqual(ck["applied"], 0)
            self.assertTrue(ck["best"]["smoke"])
