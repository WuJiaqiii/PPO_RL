import unittest
import torch
from pathlib import Path
import tempfile
from follow.batch19.experiment import Policy
from follow.evaluate import write
from batch20.runner import settings, report
from batch20.eval import setup, simulate
from batch20.approach import Approach


class Batch20(unittest.TestCase):
    def setUp(self):
        self.c, self.base = settings("configs/ablation/b20.yaml", True)

    def test_original_policy(self):
        e, blocks = setup(self.c, self.base, "regression", 81, "cpu")
        other, _ = setup(self.c, self.base, "regression", 81, "cpu")
        x = Approach(self.c, e, blocks)
        y = Policy(self.c, other, ["F7"] * len(blocks))
        for _ in range(12):
            x.step()
            y.step()
            n = e.n // len(blocks)
            torch.testing.assert_close(x.s.action[:n], y.s.action[:n])

    def test_matched_depths(self):
        e, blocks = setup(self.c, self.base, "sweep", 300, "cpu")
        e.observe()
        torch.testing.assert_close(e.sensed, e.box)
        depth = e.gap + e.ref[:, 0] - e.u.pos[:, 0]
        torch.testing.assert_close(depth, e.initial_depth, atol=0.0002, rtol=0)
        for v in (
            e.u.vel,
            e.u.rot,
            e.u.mass_ratio,
            e.u.drag,
            e.delays,
            e.gust_amp,
            e.box[:, :2],
        ):
            copies = v.chunk(len(blocks))
            for item in copies[1:]:
                torch.testing.assert_close(item, copies[0], atol=2e-5, rtol=0)
        self.assertTrue(e.visible.all())

    def test_no_future_or_plant_leakage(self):
        e, blocks = setup(self.c, self.base, "regression", 123, "cpu")
        a = Approach(self.c, e, blocks)
        for _ in range(4):
            a.step()
        actual = a.command().clone()
        e.u.drag.fill_(0)
        e.u.mass_ratio.fill_(1)
        e.gust_amp.fill_(0)
        e.paths[e.tick + 1 :] += 5
        e.ref += 1
        torch.testing.assert_close(a.command(), actual)

    def test_brake_and_fade(self):
        e, blocks = setup(self.c, self.base, "regression", 122, "cpu")
        a = Approach(self.c, e, blocks)
        ctrl = a.s.ctrl
        o = a.s.signals.current.clone()
        o.zero_()
        o[:, 0] = -9.0
        o[:, 3] = 7.5
        a.s.signals.current = o
        a.s.signals.raw[:, 0] = -10
        ctrl.target[:, 0] = 5.0
        ctrl.target[:, 1:] = 0.0
        ctrl.age.fill_(10)
        ctrl.load[:, 0] = 4.4
        cmd = a.command().chunk(3)
        self.assertTrue((cmd[1][:, 2] > cmd[0][:, 2]).all())
        o[:, 3] = 4.6
        ctrl.load[:, 0] = 4.8
        cmd = a.command().chunk(3)
        self.assertTrue((cmd[2][:, 2] < cmd[1][:, 2]).all())
        a.s.signals.raw[:, 0] = -0.5
        cmd = a.command().chunk(3)
        torch.testing.assert_close(cmd[1], cmd[2])

    def test_hold_diagnostic(self):
        from batch20.runner import post_hold

        p = dict(seconds=120, warmup_s=20)
        r = dict(acquired_s="40", bad_after_acquired_s="8", complete="1")
        self.assertTrue(post_hold(r, p))
        self.assertFalse(post_hold(dict(r, bad_after_acquired_s="8.02"), p))
        self.assertFalse(post_hold(dict(r, complete="0"), p))
        self.assertFalse(
            post_hold(dict(r, acquired_s="101", bad_after_acquired_s="0"), p)
        )

    def test_paired_report(self):
        p = self.c["campaign"]
        p["families"] = ["retain"]
        p["unseen"] = ["shifted"]
        rows = simulate(self.c, self.base, "sweep", 1, "cpu")
        depths = self.c["approach"]["depths"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dest = root / "episodes_1.csv"
            write(dest, rows)
            report(root, p, [1], depths)
            write(dest, rows[1:] + rows[1:2])
            with self.assertRaises(ValueError):
                report(root, p, [1], depths)
