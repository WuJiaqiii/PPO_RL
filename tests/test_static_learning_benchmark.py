import unittest
import torch
from scripts.run_static_learning_benchmark import Toy, advantages, evaluate, network, run, MODES


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = dict(mode='ppo', normalize=True, asymmetric=False, critic_pretrain=False,
                        effort_cost=True, envs=8, eval_envs=8, steps=8, rounds=2,
                        bc_rounds=1, updates=1, stages=1, gate=0.8)

    def test_gae_terminal(self):
        a, r = advantages(torch.ones(2, 1), torch.zeros(2, 1), gamma=0.9, lam=1)
        torch.testing.assert_close(r, torch.tensor([[1.9], [1.]]))
        torch.testing.assert_close(a, r)

    def test_observation_isolation(self):
        e = Toy(4, 'cpu')
        before = e.observe().clone()
        privileged = e.observe(asymmetric=True).clone()
        e.drag += 0.5
        torch.testing.assert_close(before, e.observe())
        self.assertFalse(torch.equal(privileged, e.observe(asymmetric=True)))

    def test_invalid_action(self):
        e = Toy(4, 'cpu')
        with self.assertRaises(ValueError):
            e.step(torch.full((4,), float('nan')))

    def test_rng_isolation(self):
        actor = network(2, 1)
        state = torch.get_rng_state().clone()
        evaluate(actor, self.cfg, 123, 0)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_all_modes(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                r = run(dict(self.cfg, mode=mode), 71, 'cpu')
                self.assertEqual(len(r['rows']), 2)
                self.assertEqual(len(r['holdout']), 1)
                self.assertIsNotNone(r['rows'][0]['bc_loss'] if mode != 'ppo' else r['rows'][0]['rmse'])

    def test_determinism(self):
        self.assertEqual(run(self.cfg, 71, 'cpu'), run(self.cfg, 71, 'cpu'))

    def test_failed_gate(self):
        r = run(dict(self.cfg, stages=2, gate=1.1), 71, 'cpu')
        self.assertFalse(r['curriculum_pass'])
        self.assertEqual(len(r['rows']), 2)
