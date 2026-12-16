import unittest, tempfile
from pathlib import Path
import torch
import numpy as np
from scripts.batch03_hold import Mixed, train
from scripts.batch03_metrics import Recorder
from scripts.hold_audit import audit, Policy
from scripts.batch03_video import project, footage, fit_editor


class ThirdBatch(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_projection(self):
        corners = np.array([[-1.0, -1.0, 2.0], [1.0, 1.0, 2.0]])
        np.testing.assert_allclose(project(corners, 90), [0.5, 0.5, 0.5, 8 / 9])
        with self.assertRaises(ValueError):
            project(-corners, 90)
        self.assertTrue(np.isfinite(fit_editor(4, 25)).all())
        self.assertEqual(footage(2, 17, 4, 20).shape, (20, 4, 4))

    def test_partial_reset(self):
        m = Mixed(16, "cpu", 42, 12)
        m.transition(torch.zeros(16, 4))
        before = m.observe().clone()
        m.reset(torch.arange(16) % 2 == 0)
        torch.testing.assert_close(before[1::2], m.observe()[1::2])
        self.assertTrue((m.env.age[::2] == 0).all())
        self.assertTrue((m.env.age[1::2] == 1).all())
        torch.testing.assert_close(m.lag[::2], m.env.observe()[::2])

    def test_recording(self):
        models = {"m": Policy("feedback")}
        r = Recorder()
        a = audit(models, 8, 11, 6, 30, "cpu", r)
        b = audit(models, 8, 11, 6, 30, "cpu")
        self.assertEqual(a[0], b[0])
        with tempfile.TemporaryDirectory() as tmp:
            r.finish(Path(tmp), models, 6, 8, 11, a[0])
            self.assertTrue((Path(tmp) / a[0][0]["worst_trace"]).exists())

    def test_first_exit(self):
        rec = Recorder()
        for t in range(4):
            x = torch.zeros(1, 20)
            x[:, 17:19] = 1
            if t >= 1:
                x[:, 3] = 2.01
                x[:, 19] = 1
            rec.data.append(x)
        with tempfile.TemporaryDirectory() as tmp:
            rec.finish(Path(tmp), ["m"], 1, 8, 5, [{"stable": 0}])
            self.assertIn("boundary,speed,0.04", (Path(tmp) / "A8_5.csv").read_text())
            self.assertEqual(len(np.load(next(Path(tmp).glob("*.npz")))["state"]), 2)

    def test_resume(self):
        c = dict(n=4, steps=6, updates=2, interval=1, val_n=2, batch=12, epochs=1)
        with tempfile.TemporaryDirectory() as tmp:

            def run(f, k):
                folder = Path(tmp) / f
                train(folder, None, 100, "cpu", dict(c, updates=k), lambda *_: None)
                return torch.load(folder / "latest.pt", weights_only=True)

            one = run("one", 2)
            run("res", 1)
            two = run("res", 2)
            self.assertEqual(one["history"], two["history"])
            for key in one["model"]:
                self.assertTrue(torch.equal(one["model"][key], two["model"][key]))
