from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
import numpy as np
from follow.config import load, validate
from follow.large import Wide, track
from follow.survey import settings, build, record
from follow.curriculum import sample

ROOT = Path(__file__).resolve().parents[1] / "configs"


class Large(unittest.TestCase):
    def setUp(self):
        self.c = load(ROOT / "training/large_scale.yaml")
        self.v = settings(ROOT / "evaluation/large_scale.yaml")
        torch.set_num_threads(1)

    def test_presets(self):
        validate(self.c)
        for f in ("long", "stress"):
            settings(ROOT / f"evaluation/{f}.yaml")
        self.c["courses"][-1]["large"]["warmup_s"] = 999
        with self.assertRaises(ValueError):
            validate(self.c)

    def test_pair(self):
        self.v.update(n=5)
        pairs, e = build(self.v, 15, "cpu", 10)
        self.assertEqual(len(pairs), 36)
        for a in [e.u.pos, e.phase, e.ref, e.speed]:
            torch.testing.assert_close(a[:5], a[-5:])
        e.observe()
        torch.testing.assert_close(e.sensed[5:10, 2:], 0.9 * e.box[:5, 2:])
        self.v.update(routes=["tour"], profiles=["combined"])
        _, single = build(self.v, 15, "cpu", 10)
        for obj in [single, e]:
            obj.transition(torch.zeros(obj.n, 4))
        torch.testing.assert_close(single.sensed, e.sensed[-5:])
        torch.testing.assert_close(single.u.pos, e.u.pos[-5:])

    def test_far_start_and_projection(self):
        self.v.update(routes=["still"], profiles=["clean"], depth=[50, 50], n=10)
        _, e = build(self.v, 17, "cpu", 10)
        e.observe()
        torch.testing.assert_close(
            e.box[:, 2] * 1920, torch.full((10,), 5.76), atol=1e-4, rtol=1e-5
        )
        self.assertTrue(e.visible.all())
        _, _, bad, _ = e.transition(torch.zeros(10, 4))
        self.assertFalse(bad.any())
        e.u.pos[1, 1] = 1501
        self.assertTrue(e.transition(torch.zeros(10, 4))[2][1])

    def test_motion_and_partial_reset(self):
        e = sample(self.c, 15, 0.3, "cpu", 42)
        self.assertTrue((e.gap[77:] == 10).all())
        mask = torch.arange(e.n) % 2 == 0
        e.transition(torch.zeros(e.n, 4))
        pos = e.u.pos.clone()
        ref = e.ref.clone()
        e.reset(mask)
        torch.testing.assert_close(pos[~mask], e.u.pos[~mask])
        torch.testing.assert_close(ref[~mask], e.ref[~mask])
        t = torch.tensor([0.0, 600.0])
        result = track(
            torch.tensor([5, 5]), t, torch.tensor([2.5, 2.5]), torch.zeros(2)
        )
        self.assertEqual(float(result[-1, 0]), 1500)

    def test_failure_penalty(self):
        with TemporaryDirectory() as tmp:
            x = np.zeros((20, 2, 26))
            x[2, 1, 4] = 1
            rows = record(Path(tmp), x, self.v, "test", True)
            self.assertEqual(rows[1]["score"], 0.1)
            self.assertFalse(rows[1]["success"])
            self.assertTrue(rows[0]["success"])
