import torch
import unittest
from batch23 import protocol
from follow.scene import LongCampaign
from follow.evaluate import failures


class SoftLimit(unittest.TestCase):
    def test_boundaries(self):
        c = protocol("pilot")
        c["backend"] = "torch"
        e = LongCampaign(c, [("a","ideal",60)], 123, "cpu", "train")
        speed = torch.full((e.n,), 8.1)
        speed[:3] = torch.tensor([8., 9., 9.01])

        def inject(action, dt):
            e.u.vel.zero_()
            e.u.vel[:, 0] = speed

        e.integrate = inject
        action = torch.zeros(e.n,4)
        bad = e.transition(action)[2]
        self.assertEqual(bad[:4].tolist(), [False,False,True,False])
        self.assertEqual(failures(e, bad | e.over, True)[:4].tolist(), [0,5,5,5])
        for _ in range(48):
            bad = e.transition(action)[2]
        self.assertFalse(bad[3])
        speed[4] = 8.
        bad = e.transition(action)[2]
        self.assertTrue(bad[3])
        self.assertFalse(bad[4])
        self.assertEqual(e.over_ticks[4].item(), 0)
        e.reset(e.index == 3)
        self.assertEqual(e.over_ticks[3].item(), 0)
