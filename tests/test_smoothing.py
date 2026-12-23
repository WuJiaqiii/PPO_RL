import unittest
import torch
from batch27 import setup
from follow.control import Flight
from follow.scene import LongCampaign


class SmoothTest(unittest.TestCase):
    def test_reset_discards_filter_history(self):
        c = setup("smooth30", 0.)
        c["backend"] = "torch"
        e = LongCampaign(c,[("smooth30","ideal",60)],427101,"cpu","train")
        f = Flight(c,e)
        f.step()
        f.velocity_stage.fill_(100)
        f.reset(e.index == 0)
        f.step()
        self.assertTrue(torch.equal(f.target[0],f.velocity_stage[0]))
        self.assertLess(float(f.target[0].abs().max()),10)
        self.assertGreater(float(f.velocity_stage[1].min()),40)

    def test_zero_tau(self):
        c = setup("preview",0.)
        self.assertEqual(c["control"]["accel_tau"],.08)
        self.assertEqual(c["control"]["velocity_tau"],0.)
