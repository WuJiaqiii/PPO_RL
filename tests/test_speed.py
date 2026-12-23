import unittest
import torch
from batch23 import PLANS, protocol
from follow.airlib import LIB
from follow.control import Flight
from follow.scene import LongCampaign


@unittest.skipUnless(LIB.exists(), "build AirLib first")
class SpeedPlan(unittest.TestCase):
    def test_budget_and_reference(self):
        c = protocol("pilot")
        blocks = [(name, "native", 60) for name in PLANS]
        e = LongCampaign(c, blocks, 419101, "cpu")
        s = Flight(c, e)
        original = c.copy()
        del original["speed_plan"]
        base = Flight(original, LongCampaign(original, blocks, 419101, "cpu"))
        n = base.e.n // len(blocks)
        for _ in range(30):
            s.step()
            base.step()
            torch.testing.assert_close(s.current[:n], base.current[:n], atol=0, rtol=0)
        s.f.zero_()
        s.f[:, 2] = -9.81
        s.load.zero_()
        v = torch.zeros_like(s.f)
        v[:, 0] = 7.
        budget = s.speed_budget(v).sqrt()
        self.assertEqual(budget[:, 0].tolist(), [7.]*n+[6.5]*n+[7.]*n)
        s.f[:, 0] = 3.
        reduced = s.speed_budget(v).sqrt()
        self.assertTrue(torch.equal(reduced[:2*n], budget[:2*n]))
        self.assertTrue(bool((reduced[2*n:] < 7).all()))
        self.assertTrue(bool((reduced >= 5).all()))
