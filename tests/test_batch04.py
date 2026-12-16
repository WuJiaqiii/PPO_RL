import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from scripts.b04_precision import Memory, Precision, Policy, fit, evaluate, score
from scripts.b04_video import fit_editors, footage, edit, metrics
from scripts.hold_audit import audit


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)

    def test_same_hold_audit(self):
        models = {"base": Policy("feedback")}
        for new, old in [(0, 0), (1, 3), (9, 8)]:
            x = evaluate(models, new, 81001, 4, 130, "cpu")[0]
            y = audit(models, old, 81001, 4, 130, "cpu")[0][0]
            for k in ("stable", "failed", "rmse_m", "final_m"):
                self.assertAlmostEqual(x[k], y[k], places=6)

    def test_reset(self):
        x = torch.ones(2, 13)
        for arm in ["P1", "P2", "P3"]:
            b = Memory(x, arm)
            b.advance(2 * x)
            before = b.pack(2 * x)
            b.reset(torch.tensor([True, False]), 3 * x)
            after = b.pack(3 * x)
            torch.testing.assert_close(before[1, 13:], after[1, 13:])
            self.assertTrue((after[0, 13:] == (0 if arm == "P1" else 3)).all())

    def test_transfer(self):
        base = Policy("feedback")
        o = torch.randn(2, 13)
        for a in ("P0", "P1", "P2", "P3", "P4"):
            x = Memory(o, a).pack(o)
            torch.testing.assert_close(Precision(a, base)(x), base(o))

    def test_ranking(self):
        v = dict(stable=1.0, failed=0.0, rmse_m=0.1, tail1_m=0.07)
        w = dict(v, stable=0.96, tail1_m=0.01)
        self.assertGreater(score([v], False), score([w], False))
        self.assertLess(score([v], True), score([w], True))
        self.assertLess(score([dict(w, failed=0.01)], True), score([v], True))

    def test_restart(self):
        base = Policy("feedback")
        with tempfile.TemporaryDirectory() as tmp:

            def run(name, updates):
                c = dict(
                    n=4,
                    steps=6,
                    interval=1,
                    val_n=2,
                    batch=12,
                    epochs=1,
                    updates=updates,
                )
                path = Path(tmp) / name
                fit(path, "P3", 201, base, "cpu", c, lambda *_: None)
                return torch.load(path / "latest.pt", weights_only=True)

            a = run("a", 2)
            run("b", 1)
            b = run("b", 2)
            self.assertEqual(a["history"], b["history"])
            for k in a["model"]:
                torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)

    def test_no_future(self):
        models, _ = fit_editors(True)
        box = footage(18, 123, 4, 60)
        first = edit(box[:31], models)
        full = edit(box, models)
        for k in ("direct", "history", "gru", "ppo"):
            np.testing.assert_allclose(full[k][:31], first[k], atol=1e-6)

    def test_source_limit(self):
        box = footage(19, 125, 4, 150)
        r = metrics(box, box[..., :2].clip(0.23, 0.77))
        self.assertLess(r["source"], 1)
        self.assertLessEqual(r["visible"], r["source"])
