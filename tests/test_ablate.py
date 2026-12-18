import unittest
from pathlib import Path
import torch
from follow.ablate import ARMS, verify, rank, optimize, perturbed
from follow.config import load
from follow.features import History, Temporal, restore, Rollout
from follow.ppo import Policy, update
from follow.curriculum import Lessons

ROOT = Path(__file__).resolve().parents[1] / "configs"


class Ablation(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.c = load(ROOT / "ablation/pilot.yaml")
        verify(self.c)

    def test_config(self):
        cfg = load(ROOT / "ablation/b13.yaml")
        verify(cfg)
        self.assertEqual(set(cfg["arms"]), set(ARMS))
        with self.assertRaises(ValueError):
            verify(dict(cfg, arms=["unknown"]))

    def test_history(self):
        for mode in ["lag", "delta", "ema"]:
            h = History(mode)
            x = torch.zeros(2, 13)
            h.step(x)
            x[:, 0] = 0.2
            y = h.step(x, torch.tensor([True, False]))
            if mode == "ema":
                torch.testing.assert_close(y[:, 0], torch.tensor([0.2, 0.07]))
            else:
                expected = [0.2, 0.0] if mode == "lag" else [0.0, 2.0]
                torch.testing.assert_close(y[:, 13], torch.tensor(expected))
        h = History("lag")
        for i in range(7):
            o = h.step(torch.full((1, 13), float(i)))
        self.assertEqual(float(o[0, 13]), 1.0)

    def test_compat(self):
        old = Policy("feedback")
        obs = torch.rand(4, 13)
        for mode in ("lag", "delta", "raw", "ema"):
            m = Temporal(mode)
            m.load_state_dict({**m.state_dict(), **old.state_dict()})
            restored = restore(dict(model=m.state_dict(), feature=mode))
            torch.testing.assert_close(old(obs), restored(History(mode).step(obs)))
        torch.testing.assert_close(
            perturbed(torch.zeros(1, 13), 2.0)[0, 0], torch.tensor(1.0)
        )

    def test_reset(self):
        courses = load(ROOT / "training/curriculum.yaml")["courses"]
        env = Rollout(Lessons(courses, torch.tensor([7, 7]), "cpu", 12, 4), "delta")
        env.transition(torch.zeros(2, 4))
        prev = env.observe().clone()
        env.reset(torch.tensor([True, False]))
        self.assertTrue(torch.equal(prev[1], env.observe()[1]))
        self.assertEqual(float(env.observe()[0, 13:].norm()), 0.0)

    def test_rank(self):
        base = [dict(success=0.95, rmse=0.2) for _ in range(8)]
        worse = [dict(success=1.0, rmse=0.01) for _ in range(8)]
        worse[0]["success"] = 0.7
        self.assertLess(rank(worse, base, self.c)[1], rank(base, base, self.c)[1])

    def test_gradient_paths(self):
        # Synthetic tensors only, no environment training.
        ref = Temporal("raw").requires_grad_(False)
        for arm in ARMS:
            if arm == "frozen":
                continue
            mode = arm if arm in ("lag", "delta", "ema") else "raw"
            m = Temporal(mode)
            x = History(mode).step(torch.randn(8, 13))
            p = torch.rand(8, 2)
            dist = m.dist(x)
            z = dist.sample()
            batch = [
                x,
                p,
                z,
                dist.log_prob(z).sum(1).detach(),
                torch.randn(8),
                torch.randn(8),
            ]
            cfg = dict(self.c, batch=4, epochs=2)
            if arm == "ppo":
                import copy

                check = copy.deepcopy(m)
                torch.manual_seed(2)
                update(check, torch.optim.Adam(check.parameters()), batch, cfg)
                torch.manual_seed(2)
            stats = optimize(
                m,
                ref,
                torch.optim.Adam(m.parameters()),
                batch,
                cfg,
                arm,
                torch.arange(8) < 3,
            )
            self.assertEqual(stats["gradient_steps"], 1 if arm == "a2c" else 4)
            if arm == "ppo":
                for a, b in zip(m.parameters(), check.parameters()):
                    torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
