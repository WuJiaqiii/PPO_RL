import copy
import unittest
from types import SimpleNamespace
import torch
from follow.batch17.agent import Actor, ARMS, Signals, Stream, Learner, select, shaping
from follow.batch17.eval import episodes, cases, failures, REASONS, travel
from follow.batch17.runner import environment, stages, configure, rank, protect
from follow.batch16.eval import episodes as reference


class Batch17(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.base = configure(
            SimpleNamespace(config="configs/ablation/b17.yaml", smoke=True, pilot=False)
        )

    def env(self, i=8):
        return environment(self.c, self.base, i, "cpu", 94)

    def test_design(self):
        c, _ = configure(
            SimpleNamespace(
                config="configs/ablation/b17.yaml", smoke=False, pilot=False
            )
        )
        self.assertEqual(len(ARMS), 24)
        self.assertEqual(set(select(groups="ABCD")), set(ARMS))
        self.assertEqual(select(["A0", "C1", "D0", "B0"]), ["A0"])
        self.assertEqual(set(stages(c, "C4")), set(range(11)))
        for a in ARMS:
            self.assertEqual(len(stages(c, a)), 40)
        self.assertEqual(len(cases(c, "primary")), 20)
        self.assertEqual(len(cases(c, "ramp")), 8)

    def test_signals(self):
        o = torch.zeros(2, 13)
        o[:, 0] = 1
        z = torch.zeros(2)
        s = Signals(ARMS["A1"], self.c)
        x = s.push(o, 5 * o[:, :3], z, 0.02)
        self.assertEqual(x[0, 0], 2)
        s = Signals(ARMS["B2"], self.c)
        x = s.push(o, o[:, :3], z, 0.02)
        self.assertEqual(x[:, 13:].abs().sum(), 0)
        x = s.push(
            o,
            o[:, :3] + 0.04,
            z + 0.03,
            0.02,
            torch.tensor([True, False]),
            torch.zeros(2, 4),
        )
        torch.testing.assert_close(x[1, 13:16], torch.full((3,), 2.0))
        self.assertEqual(x[0, 13:].abs().sum(), 0)
        self.assertAlmostEqual(float(s.rate[1]), 1.5)
        self.assertLess(s.smooth[1, 0], s.diff[1, 0])

    def test_slew_limit(self):
        s = Signals(ARMS["A7"], self.c)
        o = torch.zeros(1, 13)
        raw = o[:, :3]
        x = s.push(o, raw, o[:, 0], 0.02)
        x = s.push(o, raw - 0.1, o[:, 0], 0.02, action=torch.zeros(1, 4))
        self.assertAlmostEqual(
            float(x[:, 13:15].norm()), 0.02 * self.c["control"]["estimate_slew_mps2"]
        )

    def test_feedback(self):
        a = torch.zeros(1, 13)
        a[0, 3] = 2.0
        for t, expected in [
            ("A0", 2.2),
            ("A2", 1.1),
            ("A3", 0.0),
            ("A4", 2.36),
            ("A6", 0.0),
        ]:
            m = Actor(ARMS[t], self.c)
            x = (
                torch.cat([a, torch.tensor([[1.0, 0.0]])], 1)
                if t == "A4"
                else torch.cat([a, torch.zeros(1, 2)], 1)
            )
            self.assertAlmostEqual(float(m(x)[0, 2].detach()), expected, places=5)
        self.assertLess(Actor(ARMS["A5"], self.c)(a)[0, 2], 2.2)

    def test_features_reset_and_no_privileged_inputs(self):
        for t in ["A3", "A7", "A4", "B1", "B2", "B3", "B4", "B5"]:
            s = Stream(self.env(), ARMS[t], self.c)
            s.transition(torch.zeros(8, 4))
            before = s.actor().clone()
            mask = torch.arange(8) < 4
            s.reset(mask)
            torch.testing.assert_close(s.actor()[~mask], before[~mask])
            fresh = Stream(s.e, ARMS[t], self.c)
            torch.testing.assert_close(s.actor()[mask], fresh.actor()[mask])
            perm = s.actor().clone()
            v = s.value_input()
            s.e.ref += 3
            s.e.wind += 999
            s.rel_v += 100
            self.assertFalse(torch.equal(v, s.value_input()))
            torch.testing.assert_close(s.actor(), perm)

    def test_reward_replacement(self):
        e = self.env()
        a = torch.ones(8, 4)
        valid = torch.ones(8, dtype=torch.bool)
        for t in ["D1", "D2", "D3", "D4"]:
            y = shaping(ARMS[t], self.c, e, torch.ones(8, 3), a, a, valid)
            self.assertTrue(torch.isfinite(y).all())
            self.assertTrue((y[~e.large] == 0).all())
            if t == "D4":
                torch.testing.assert_close(
                    y[e.large], torch.full_like(y[e.large], 0.08)
                )
            else:
                self.assertTrue((y[e.large] <= 0).all())

    def test_control_matches_b16(self):
        rows = cases(self.c, "primary")[:3]
        m = Actor(ARMS["A0"], self.c)
        a = episodes(m, self.c, self.base, rows, 92, "cpu", "primary")
        b = reference(m, self.c, self.base, rows, 92, "cpu", "primary", 10)
        for x, y in zip(a, b):
            for k in [
                "complete",
                "success",
                "score",
                "rmse_m",
                "clip",
                "tail_bias_m",
                "tail_slope_mps",
            ]:
                self.assertAlmostEqual(x[k], y[k], places=4)

    def test_failure_reasons(self):
        e = self.env()
        e.outside = torch.zeros(8, dtype=torch.bool)
        e.visible.fill_(True)
        e.range.fill_(10)
        e.err.zero_()
        e.u.rot[0, 2, 2] = 0.5
        e.u.rot[1, 0, 0] = 0.4
        codes = failures(e, torch.arange(8) < 2)
        self.assertEqual(
            [REASONS[i] for i in codes[:3]], ["tilt", "heading", "complete"]
        )

    def test_ramp(self):
        f = lambda t: travel(t, 60, 5, 2, 3)
        self.assertEqual([f(t) for t in [59, 60, 65, 66]], [118, 120, 132.5, 135.5])
        self.assertAlmostEqual((f(62.501) - f(62.499)) / 0.002, 2.5)

    def test_critic_and_delay(self):
        for a, n in [("A0", 29), ("C0", 13)]:
            s = Stream(self.env(), ARMS[a], self.c)
            self.assertEqual(s.value_input().shape, (8, n))
        d = Learner("C5", self.c, "cpu")
        r = d.run(self.env(), 8)
        self.assertEqual(r["actor_updates"] * 2, r["gradient_steps"])
        self.assertGreater(r["actor_updates"], 0)

    def test_guard(self):
        d = Learner("C6", self.c, "cpu")
        d.run(self.env(), 8)
        state = dict(
            rollbacks=0,
            anchor=copy.deepcopy(d.checkpoint()),
            best=dict(complete=1.0, score=0.5),
        )
        d.run(self.env(), 8)
        self.assertTrue(protect(d, state, dict(complete=0.5, score=0.4)))
        self.assertEqual(d.buf.size, 64)
        self.assertEqual(d.count, 2)
        self.assertAlmostEqual(
            d.opts["actor"].param_groups[0]["lr"], d.cfg["actor_lr"] * 0.5
        )
        for k, t in d.m.state_dict().items():
            torch.testing.assert_close(t, state["anchor"]["models"]["actor"][k])
        self.assertFalse(protect(d, state, state["best"]))
        self.assertGreater(
            rank(dict(complete=1, score=0, error=8)),
            rank(dict(complete=1, score=0, error=11)),
        )

    def test_resume(self):
        for tag in ["B5", "C6"]:
            a = Learner(tag, self.c, "cpu")
            a.run(self.env(), 8)
            b = Learner(tag, self.c, "cpu")
            b.restore(copy.deepcopy(a.checkpoint()))
            for learner in (a, b):
                torch.manual_seed(11)
                learner.run(self.env(10), 8)
            for l, r in zip(a.m.parameters(), b.m.parameters()):
                torch.testing.assert_close(l, r, rtol=0, atol=0)
