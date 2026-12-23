import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from follow.batch19.motion import draw, Campaign
from follow.batch19.experiment import Policy, simulate
from follow.batch19.runner import settings
from follow.batch19.report import report, paired, rank
from follow.batch18.control import Stream, Residual
from follow.evaluate import write


class Batch19(unittest.TestCase):
    def setUp(self):
        self.c, self.base = settings("configs/ablation/b19.yaml", True, None)
        self.p = self.c["campaign"]

    def test_paths(self):
        for family in self.p["families"] + self.p["unseen"]:
            x, details = draw(family, 31, 1, 6000)
            y, _ = draw(family, 31, 1, 6000)
            other, _ = draw(family, 32, 1, 6000)
            np.testing.assert_array_equal(x, y)
            self.assertFalse(np.array_equal(x, other))
            self.assertTrue(np.all(x[0] == 0))
            self.assertLess(details["target_max"], 7)
            self.assertLess(
                np.linalg.norm(np.diff(x, n=2, axis=0), axis=1).max() * 2500, 8
            )
            self.assertLessEqual(np.abs(x[:, 2]).max(), 4.61)
            if family == "stopgo":
                self.assertTrue(np.any(np.diff(x[:, 0]) == 0))

    def test_paired_dynamics(self):
        e = Campaign(self.c, self.base, ["load", "shifted"], 17, "cpu", ["M6", "M7"])
        for name in (
            "pos",
            "vel",
            "rot",
            "drag",
            "mass_ratio",
            "tau_rate",
            "tau_thrust",
        ):
            v = getattr(e.u, name)
            torch.testing.assert_close(*v.chunk(2))
        self.assertEqual(e.u.vel[:2].abs().sum(), 0)
        self.assertGreater(e.u.vel[2:4].abs().sum(), 0)
        e.observe()
        torch.testing.assert_close(e.sensed, e.box)
        cmd = torch.full((e.n, 4), 0.01)
        for i in range(55):
            e.transition(cmd)
            torch.testing.assert_close(e.applied, cmd * (e.delays <= i)[:, None])
            torch.testing.assert_close(*e.u.pos.chunk(2))
            torch.testing.assert_close(e.sensed, e.box)
        self.assertEqual(e.tick, 55)
        torch.testing.assert_close(e.u.drag, e.after)
        self.assertAlmostEqual(e.u.drag[1].item(), 0.195, places=5)

    def test_reference_matches_batch18(self):
        names = ["M5", "M6", "M7"]
        envs = [
            Campaign(self.c, self.base, ["delay", "mixed"], 123, "cpu", names)
            for _ in range(2)
        ]
        policy = Policy(self.c, envs[0], names)
        ref = Stream(envs[1], self.c, torch.tensor([5, 6, 7]).repeat_interleave(4))
        for _ in range(10):
            policy.step()
            ref.actor()
            ref.transition(torch.zeros_like(ref.cmd))
            torch.testing.assert_close(policy.s.action, ref.action)

    def test_no_future_leakage(self):
        e = Campaign(self.c, self.base, ["load"], 1, "cpu", ["M7", "F7"])
        s = Policy(self.c, e, ["M7", "F7"]).s
        x = s.actor().clone()
        e.paths[1:] += 4
        e.u.drag.fill_(0.8)
        e.after.fill_(2)
        torch.testing.assert_close(x, s.actor())

    def test_scoring_and_resume_validation(self):
        p = self.p
        p["candidates"] = ["M6", "M7"]
        p["families"] = ["retain", "load"]
        p["unseen"] = ["shifted"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            key = p["heldout"][0]
            rows = simulate(self.c, self.base, "heldout", key, "cpu")
            file = path / f"episodes_{key}.csv"
            write(file, rows)
            tab, data = report(path, p, "heldout")
            self.assertEqual(len(tab), 2)
            paired(path, p, data, "M7")
            with (path / "paired.csv").open() as f:
                results = list(csv.DictReader(f))
            self.assertEqual([int(x["episodes"]) for x in results], [6, 4, 2])
            write(file, rows[1:] + [rows[1]])
            with self.assertRaises(ValueError):
                report(path, p, "heldout")

    def test_worst_group_before_global(self):
        m = dict(
            eligible=1,
            worst_success=0.7,
            success=0.9,
            worst10_mae=1.0,
            penalized_mae=0.2,
            model="M7",
        )
        self.assertLess(rank(m), rank(dict(m, success=0.95, worst_success=0.6)))
        self.assertLess(rank(m), rank(dict(m, eligible=0, success=1.0)))

    def test_ppo(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "last.pt"
            model = Residual(self.c)
            names = ["M6", "M6_PPO"]
            e = Campaign(self.c, self.base, ["mixed"], 11, "cpu", names)
            torch.save(dict(model=model.state_dict(), arm="M6", step=40), path)
            with torch.no_grad():
                p = Policy(self.c, e, names, path)
                p.step()
                torch.testing.assert_close(*p.s.action.chunk(2))
            torch.save(dict(model=model.state_dict(), arm="M6", step=0), path)
            with self.assertRaises(ValueError):
                Policy(self.c, e, names, path)
