import io
import unittest
from types import SimpleNamespace
import torch
from follow.batch16.agent import ARMS, DIMS, Inputs, History, Learner, Actor, Replay
from follow.batch16.eval import grid, trial, episodes
from follow.batch16.runner import settings, training_env
from follow.batch16.vat import scores


class Batch16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.base = settings(
            SimpleNamespace(config="configs/ablation/b16.yaml", smoke=True, pilot=False)
        )

    def env(self, key=3):
        return training_env(self.c, self.base, self.c["stages"][1], "cpu", key)

    def test_shapes_and_privacy(self):
        self.assertEqual(len(ARMS), 10)
        e = self.env()
        for name, spec in ARMS.items():
            s = Inputs(e, spec)
            self.assertEqual(s.value_input().shape, (8, DIMS[spec.critic]))
            m = Actor(spec, 64)
            with torch.no_grad():
                m.actor[-1].weight.normal_()
            before = m(s.actor())
            e.wind += 1
            s.rel_v += 10
            torch.testing.assert_close(before, m(s.actor()), rtol=0, atol=0)
            self.assertEqual(s.actor().size(1), 41 if spec.history else 13)
            self.assertTrue(torch.isfinite(m.sample(s.actor())[1]).all())

    def test_timing_reset(self):
        o = torch.zeros(2, 13)
        h = History(o)
        for i in range(1, 7):
            h.advance(o + i, torch.ones(2, 4))
        self.assertEqual(
            h.actor(True)[1, [0, 13, 26, 39, 40]].tolist(), [6, 4, 1, 1, 1]
        )
        h.reset(torch.tensor([True, False]), o - 1)
        self.assertEqual(
            h.actor(True)[0, [0, 13, 26, 39, 40]].tolist(), [-1, -1, -1, 0, 0]
        )
        self.assertEqual(h.act.sum().item(), 20)

    def test_clip_tanh(self):
        actor = Actor(ARMS["M01"], 64)
        x = torch.ones(4, 13) * 1000.0
        a, lp = actor.sample(x)
        self.assertTrue(torch.isfinite(lp).all())
        self.assertTrue((a.abs() <= 1).all())

    def test_buffer(self):
        buf = Replay(5)
        buf.add(torch.arange(3))
        buf.add(torch.arange(3, 6))
        self.assertEqual(buf.data[0].tolist(), [5, 1, 2, 3, 4])
        self.assertEqual((buf.pos, buf.size), (1, 5))

    def test_training_and_resume(self):
        for arm in ["K3", "H2"]:
            a = Learner(arm, self.c, "cpu")
            a.run(self.env(), 8)
            f = io.BytesIO()
            torch.save(a.checkpoint(), f)
            f.seek(0)
            b = Learner(arm, self.c, "cpu")
            b.restore(torch.load(f, weights_only=True))
            for learner in [a, b]:
                torch.manual_seed(327)
                learner.run(self.env(4), 8)
            for x, y in zip(a.m.parameters(), b.m.parameters()):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            if arm == "H2":
                self.assertEqual(b.buf.size, 96)
                self.assertFalse(b.buf.data[4][-1].item())
                self.assertFalse(b.target[0][0].weight.requires_grad)

    def test_grid(self):
        c = self.c
        self.assertEqual(len(list(grid(c, "primary"))), 20)
        rows = list(grid(c, "scan"))
        e = trial(c, self.base, rows, 2, 9, "cpu", 10)
        self.assertTrue((e.speed[:4] == 0).all())
        self.assertAlmostEqual(float(e.u.vel[6, 0]), 0.5, places=2)
        self.assertTrue((e.u.vel[4] == 0).all())
        rows = list(grid(c, "primary"))[:2]
        m = Actor(ARMS["H0"], 64)
        data = episodes(m, c, self.base, rows, 12, "cpu", "primary", 10)
        for r in data:
            self.assertAlmostEqual(
                sum(
                    r[k]
                    for k in [
                        "score",
                        "position_only",
                        "center_only",
                        "both",
                        "dead_fraction",
                    ]
                ),
                1.0,
                places=5,
            )
            self.assertAlmostEqual(
                1
                + sum(
                    r[k]
                    for k in ["position", "progress", "effort", "tilt", "failure_cost"]
                ),
                r["reward"],
                places=5,
            )
            self.assertIsNone(r["first_2s_start"])

    def test_vat(self):
        self.assertEqual(scores(0.5, 0.0, 0.0), (1.0,) * 4)
        self.assertEqual(scores(-0.5, 0.0, 0.0), (0.0,) * 4)
        self.assertAlmostEqual(scores(0.75, 0.0, 0.0)[-1], 2.5 / 3)
        self.assertEqual(scores(1.0, 0.0, 0.0), (0.0,) * 4)
