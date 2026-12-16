import unittest
import torch
from scripts.run_basic_hover import FixedHover, run

class HoverTests(unittest.TestCase):
    def test_equilibrium(self):
        e=FixedHover(2,'cpu',71); e.u.pos[:,2]=-10
        for _ in range(50): e.step(torch.zeros(2))
        self.assertEqual(e.tick,1000)
        torch.testing.assert_close(e.u.pos[:,2],torch.full((2,),-10.0))
        torch.testing.assert_close(e.u.rot,e._eye)
        self.assertFalse(e.failed.any())

    def test_tilt_dynamics(self):
        e=FixedHover(1,'cpu',71); e.u.pos[:,2]=-10
        e.u.rate[:,0]=0.2
        e.step(torch.zeros(1))
        self.assertNotEqual(float(e.u.rot[0,1,2]),0)
        torch.testing.assert_close(e.u.rot.transpose(1,2)@e.u.rot,e._eye,atol=1e-5,rtol=1e-5)

    def test_unsafe_absorbs(self):
        e=FixedHover(1,'cpu',71); e.u.pos[:,2]=-8
        e.step(torch.zeros(1)); self.assertTrue(e.failed.item())
        self.assertEqual(e.first_failure.item(),1)
        p=e.u.pos.clone(); e.step(torch.ones(1)); torch.testing.assert_close(e.u.pos,p)

    def test_action_rejection(self):
        e=FixedHover(1,'cpu',71)
        with self.assertRaises(ValueError): e.step(torch.tensor([float('nan')]))

    def test_smoke(self):
        cfg=dict(envs=2,eval_envs=2,steps=4,rounds=1,updates=1,gate=.8)
        r=run(cfg,71,'cpu'); self.assertTrue(r['rows']); self.assertTrue(r['holdout'])

if __name__=='__main__': unittest.main()
