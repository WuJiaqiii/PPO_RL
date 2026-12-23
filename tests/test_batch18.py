import unittest
from types import SimpleNamespace
from pathlib import Path
import tempfile
import zipfile

import torch
from follow.batch16.eval import trial
from follow.batch17 import agent
from follow.batch18.control import ARMS, Residual, Stream, force
from follow.batch18.eval import evaluate
from follow.batch18.runner import settings, Learner, package, rank
from follow.batch18.scene import cases, Motion


class Batch18(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.base = settings(
            SimpleNamespace(
                config="configs/ablation/b18.yaml", seeds=None, smoke=True, pilot=False
            )
        )
        cls.rows = cases(cls.c, cls.c["motion"]["suites"])

    def env(self, rows=None):
        return Motion(self.c, self.base, rows or self.rows, 2, 31, "cpu", 20)

    def test_protocol(self):
        self.assertEqual(len(self.rows), 40)
        for stage in self.c["motion"]["stages"]:
            self.assertNotIn("stress", stage["suites"])
        self.assertGreater(
            rank(dict(complete=1, success=0, score=0, penalized_mae=3)),
            rank(dict(complete=0.9, success=0.9, score=0.9, penalized_mae=0.1)),
        )
        e = self.env()
        torch.testing.assert_close(e.route(torch.zeros_like(e.speed)), e.ref)
        for _ in range(4):
            o = e.observe()
            torch.testing.assert_close(e.sensed, e.box)
            torch.testing.assert_close(
                force(o), -e.u.rot[:, :, 2] * e.u.thrust[:, None], atol=1e-5, rtol=1e-5
            )
            e.transition(o.new_zeros(e.n, 4))
        self.assertTrue(e.wind.abs().sum() > 0)

    def test_a7_matches_original_on_legacy_cases(self):
        rows = cases(self.c, ["fast", "drag"])
        e = self.env(rows)
        ref = trial(
            self.c,
            self.base,
            [dict(r, profile="clean") for r in rows],
            2,
            31,
            "cpu",
            20,
        )
        old = agent.Stream(ref, agent.ARMS["A7"], self.c)
        policy = agent.Actor(agent.ARMS["A7"], self.c)
        s = Stream(e, self.c, torch.zeros_like(e.ids))
        for _ in range(6):
            s.actor()
            a = policy(old.actor()).detach().tanh()
            torch.testing.assert_close(s.cmd.tanh(), a, atol=2e-5, rtol=1e-5)
            old.transition(a)
            s.transition(torch.zeros_like(a))
            torch.testing.assert_close(e.u.pos, ref.u.pos)
            torch.testing.assert_close(e.wind, ref.wind)

    def test_causal_and_partial_reset(self):
        e = self.env()
        s = Stream(e, self.c, torch.full_like(e.ids, 6))
        for _ in range(5):
            s.actor()
            s.transition(torch.zeros_like(s.cmd))
        x = s.actor().clone()
        before = e.u.pos.clone()
        done = e.ids % 2 == 0
        s.reset(done)
        torch.testing.assert_close(s.actor()[~done], x[~done])
        torch.testing.assert_close(e.u.pos[~done], before[~done])
        for col in (s.ctrl.load, s.ctrl.acc, s.ctrl.age, s.signals.diff):
            self.assertEqual(float(col[done].abs().sum()), 0.0)
        torch.testing.assert_close(
            (e.gap + e.ref[:, 0] - e.u.pos[:, 0])[done],
            e.initial_depth[done],
            atol=0.0002,
            rtol=0.0,
        )
        torch.testing.assert_close(e.u.vel[done], torch.zeros_like(e.u.vel[done]))
        s.reset(~done)
        v = (e.route(torch.full_like(e.speed, e.dt)) - e.ref) / e.dt
        torch.testing.assert_close(e.u.vel[~done], v[~done])
        x = s.actor().clone()
        e.ref.add_(12)
        e.u.drag.fill_(0.8)
        e.speed.mul_(2)
        e.phase.add_(3)
        torch.testing.assert_close(s.actor(), x)

    def test_zero_residual_and_gradients(self):
        e = self.env(self.rows[:4])
        s = Stream(e, self.c, torch.full_like(e.ids, 6))
        q = Learner(self.c, "cpu")
        self.assertEqual(s.actor().shape, (8, 25))
        self.assertEqual(s.value_input().shape, (8, 29))
        self.assertTrue((q.m(s.actor()) == 0).all())
        before = s.cmd.clone()
        s.transition(torch.ones_like(before))
        self.assertTrue(((s.action - before.tanh()).abs() <= s.ctrl.bound + 1e-6).all())
        stats = q.ppo(s, 8)
        self.assertGreater(stats["actor_grad"], 0)
        self.assertGreater(stats["critic_grad"], 0)
        self.assertGreater(q.m.net[-1].weight.abs().sum().item(), 0)

    def test_pairing(self):
        models = {"M6": ("M6", None), "init": ("M6", Residual(self.c))}
        r = evaluate(self.c, self.base, self.rows[:4], models, 99, "cpu")
        for a, b in zip(r[:8], r[8:]):
            self.assertEqual(dict(a, model="init"), b)

    def test_lite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in (
                "state.pt",
                "best.pt",
                "training.csv",
                "movie.mp4",
                "trace.npz",
                "manifest.json",
            ):
                (root / name).write_bytes(b"x")
            package(root)
            with zipfile.ZipFile(root / "batch18_lite.zip") as z:
                self.assertEqual(set(z.namelist()), {"training.csv", "manifest.json"})
