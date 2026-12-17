import tempfile
import unittest
from pathlib import Path
import torch
from scripts.b07_env import Filming, HOLD, HoldCourses, box_features, curriculum
from scripts.run_batch07 import film_panel, retention, Policy
from scripts.b04_precision import evaluate


class Courses(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(curriculum(HOLD, "reverse", 0), (9,))
        self.assertEqual(curriculum(HOLD, "mixed", 3), HOLD)
        for k in range(1, 4):
            slots = curriculum(HOLD, "replay", k)
            self.assertEqual(slots.count(HOLD[k]) / len(slots), 0.75)
        for case, code in zip(HOLD, (0, 3, 5, 8)):
            e = HoldCourses(5, "cpu", 9, 30, (case,))
            self.assertTrue((e.case == code).all())

    def test_retention(self):
        scores = [0.15, 0.8, 0.9, 0.7, 0.5]
        rows = [
            dict(case=i, stage=k, score=s, success=s, exit=0)
            for k, s in enumerate(scores)
            for i in [0, 11]
        ]
        before, unseen = retention(rows, HOLD, "serial")
        self.assertAlmostEqual(before["forgetting_pp"], 40.0)
        self.assertAlmostEqual(before["backward_pp"], -30.0)
        self.assertIsNone(unseen["first_stage"])
        self.assertIsNone(retention(rows, HOLD, "mixed")[0]["forgetting_pp"])

    def test_measure_and_reset(self):
        e = Filming(4, "cpu", 32, 16, (1,))
        self.assertTrue(torch.allclose(box_features(e.box), e.u.pos - e.ref, atol=1e-6))
        o, _, _, _ = e.transition(torch.zeros(4, 4))
        self.assertEqual(o.shape, (4, 13))
        self.assertTrue((e.ref[:, 0] > 0).all())
        prev = e.ref.clone()
        e.reset(torch.tensor([True, False, True, False]))
        self.assertTrue(torch.equal(e.ref[1::2], prev[1::2]))
        self.assertTrue((e.ref[::2, 0] == 0).all())
        e.u.pos[0, 0] = 1.2
        e.u.pos[1, 1] = 2.0
        _, _, bad, _ = e.transition(torch.zeros(4, 4))
        self.assertTrue(bad[:2].all())

    def test_paired(self):
        m = Policy("feedback")
        with tempfile.TemporaryDirectory() as out:
            rows = film_panel({0: m, 4: m}, 5, 1, 5, 10, "cpu", Path(out))
        for key in ("score", "exit", "error_m", "center"):
            self.assertAlmostEqual(rows[0][key], rows[1][key], places=5)

    def test_case_labels(self):
        for case in [11, 13, 14, 15, 16, 17, 18]:
            result = evaluate({"x": Policy("feedback")}, case, 301, 2, 5, "cpu")
            self.assertEqual(result[0]["case"], case)
