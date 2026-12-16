import unittest
import torch
from scripts.run_position_hold import Hold, Policy, gae, collect, update, evaluate


class TestHold(unittest.TestCase):
    def test_trim(self):
        h = Hold(4, "cpu", 1, 1, 3)
        h.u.pos[:] = h.ref
        h.u.vel.zero_()
        h.u.rot.copy_(h._eye)
        o, _, bad, _ = h.transition(torch.zeros(4, 4))
        self.assertFalse(bad.any())
        self.assertLess(o.abs().max(), 1e-6)
        h.transition(torch.eye(4))
        self.assertTrue((h.u.rate[1:].diag() > 0).all())
        self.assertLess(h.u.vel[0, 2], 0)

    def test_partial_reset(self):
        h = Hold(2, "cpu", 7, 2, 1)
        h.u.pos[0, 0] = 4
        o, _, bad, end = h.transition(torch.zeros(2, 4))
        self.assertTrue(end.all())
        h.reset(bad)
        self.assertEqual(h.age.tolist(), [0, 1])
        self.assertTrue(torch.equal(o[1], h.observe()[1]))

    def test_bootstrap(self):
        r = torch.ones(2, 2)
        fail = torch.tensor([[True, False], [False, False]])
        adv = gae(r, r * 0, r * 2, fail, torch.ones_like(fail))
        torch.testing.assert_close(adv[0], torch.tensor([1.0, 2.99]))

    def test_learn(self):
        torch.set_num_threads(1)
        h = Hold(4, "cpu", 7, 2, 3)
        m = Policy("scratch")
        data, _, _ = collect(h, m, 5)
        update(m, torch.optim.Adam(m.parameters()), data, dict(epochs=1, batch=10))
        self.assertTrue((m.linear.weight.abs().sum(1) > 0).all())

    def test_evaluation(self):
        m = Policy("feedback")
        args = (m, dict(eval_n=3, horizon=5), "cpu", 2, 123)
        self.assertEqual(evaluate(*args), evaluate(*args))
