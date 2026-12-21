import unittest
import torch
from follow.b15_env import Stream, Trials, cases
from follow.batch15 import NearAdapter, evaluate
from follow.config import load
from follow.b15_env import ScalePolicy


class Batch15(unittest.TestCase):
    def setUp(self):
        self.c = load("configs/ablation/b15.yaml")
        self.base = load(self.c["training"])
        self.c["n"] = 2

    def trial(self, rows):
        return Trials(self.c, self.base, rows, 2, 350001, "cpu", 50)

    def test_grid(self):
        self.assertEqual(
            [len(list(cases(self.c, k))) for k in ["A", "B", "D", "long"]],
            [66, 180, 153, 6],
        )
        rows = list(cases(self.c, "B"))
        e = self.trial([rows[0], rows[-1]])
        torch.testing.assert_close(
            e.initial_depth, torch.tensor([10.0, 10.0, 100.0, 100.0])
        )
        torch.testing.assert_close(e.speed, torch.tensor([1.0, 1.0, 5.0, 5.0]))

    def test_pairing(self):
        a, b = [dict(profile=p, route="line") for p in ("plus", "minus")]
        e = self.trial([a, b])
        e.observe()
        torch.testing.assert_close(
            e.sensed[:2, 2:] / e.sensed[2:, 2:], torch.full((2, 2), 1.1 / 0.9)
        )
        e.transition(torch.zeros(4, 4))
        torch.testing.assert_close(e.u.pos[:2], e.u.pos[2:])
        other = self.trial([b])
        other.transition(torch.zeros(2, 4))
        torch.testing.assert_close(e.sensed[2:], other.sensed)

    def test_temporal(self):
        e = self.trial([dict(route="line", profile="clean")])
        s = Stream(e, "multi")
        self.assertTrue((s.obs[:, 14:] == 0).all())
        s.transition(torch.zeros(2, 4))
        before = s.obs.clone()
        s.reset(torch.tensor([True, False]))
        torch.testing.assert_close(before[1], s.obs[1])
        self.assertTrue((s.obs[0, 14:] == 0).all())

    def test_clockwise(self):
        e = self.trial(
            [dict(route="circle", profile="clean", direction=k) for k in (-1, 1)]
        )
        d = e.route(torch.full((4,), 0.1)) - e.start
        self.assertTrue(((d[:2] * d[2:]).sum(1) < 0).all())

    def test_near_rate(self):
        m = ScalePolicy("multi")
        with torch.no_grad():
            m.extra.weight.copy_(torch.eye(4))
        model = NearAdapter(m)
        x = torch.zeros(2, 13)
        torch.testing.assert_close(model(x), m(torch.zeros(2, 17)))
        x[:, 0] = 0.1
        self.assertGreater(
            float(
                (model(x) - m(torch.cat([x, torch.zeros(2, 4)], 1)))
                .abs()
                .max()
                .detach()
            ),
            0,
        )

    def test_signed_error(self):
        m = ScalePolicy("raw")
        row = dict(route="line", profile="clean", depth=50, speed=2)
        result = list(evaluate(m, self.c, self.base, [row], 1, "cpu", "B", True))
        self.assertTrue(
            all(r["signed_range_m"] > 39 and not r["entered"] for r in result)
        )
