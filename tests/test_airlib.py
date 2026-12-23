import unittest
import torch
from follow.airlib import Fleet, LIB
from follow.plant import Plant
from follow.runner import settings
from follow.scene import LongCampaign


@unittest.skipUnless(LIB.exists(), "run bash build_airlib.sh first")
class Physics(unittest.TestCase):
    def test_wind_mass_rates_and_thrust(self):
        u = Plant(10, "cpu").u
        u.mass_ratio[3] = 1.06
        u.vel[8:, 0] = 5
        u.drag[9] *= 2
        a = torch.zeros(10, 4)
        a[4:7, 1:] = torch.eye(3) * .5
        a[7, 0] = 1
        wind = torch.zeros(10)
        wind[1:3] = torch.tensor([4., -4.])
        fleet = Fleet(10)
        for _ in range(25):
            fleet.step(u, a, wind)
        self.assertLess(float(u.vel[0].norm()), .01)
        self.assertGreater(float(u.vel[1, 1]), .01)
        self.assertLess(float(u.vel[2, 1]), -.01)
        self.assertGreater(float(u.vel[3, 2]), .2)
        torch.testing.assert_close(u.rate[4:7], a[4:7, 1:], atol=.01, rtol=.01)
        self.assertLess(float(u.vel[7, 2]), -3)
        self.assertGreater(float(u.thrust[7]), 16)
        self.assertLess(float(u.vel[9, 0]), float(u.vel[8, 0]))
        self.assertTrue(torch.allclose(u.rot.det(), torch.ones(10), atol=1e-5))

    def test_pairing_and_partial_reset(self):
        c = settings("configs/follow.yaml", smoke=True)
        c.update(backend="airlib", wind_mps=4)
        e = LongCampaign(c, [("a","ideal",60), ("b","ideal",60)], 101, "cpu", "train")
        half = e.n // 2
        zero = torch.zeros(e.n,4)
        e.transition(zero)
        first = e.u.vel.clone()
        torch.testing.assert_close(first[:half], first[half:], rtol=0, atol=0)
        mask = e.index == 0
        e.reset(mask)
        e.transition(zero)
        torch.testing.assert_close(e.u.vel[1:half], e.u.vel[half+1:], rtol=0, atol=0)
        self.assertEqual(e.age.tolist(), [1]+[2]*(e.n-1))
        self.assertLess(float((e.u.vel[0]-first[0]).norm()), .001)
