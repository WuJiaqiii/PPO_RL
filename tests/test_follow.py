import tempfile
import unittest
from pathlib import Path
import torch
import numpy as np

from follow.plant import exp_so3
from follow.ppo import Policy, collect, update
from follow.scene import FOLLOW, Filming, box_features
from follow.tasks import spans, TASKS, route, Mission
from follow.evaluate import report, simulate, record
from follow.camera import CameraTraining, BoxFilter, fit_gain


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rotation(self):
        r = exp_so3(torch.randn(32, 3) * 0.4)
        torch.testing.assert_close(
            r.transpose(1, 2) @ r, torch.eye(3).expand_as(r), atol=2e-6, rtol=1e-6
        )

    def test_schedules(self):
        for task, duration in zip(TASKS, [30, 60, 60, 60, 60, 90, 180, 90]):
            path = route(task, torch.tensor([0.0, 1.2]))
            self.assertEqual(len(path), duration * 50)
            dp = path.diff(dim=0).norm(dim=2)
            self.assertLess(float(dp.max()), 0.01)
            for start, end, _ in spans(task):
                if start:
                    self.assertLess(float(dp[start - 1].max()), 0.0001)
            self.assertTrue(torch.equal(path[-1], path[-100]))

    def test_pair(self):
        env = Mission(["T06", "T08"], 5, "cpu", 19, False)
        for tensor in (env.u.pos, env.u.vel, env.u.rot, env.path.transpose(0, 1)):
            torch.testing.assert_close(tensor[:5], tensor[5:])
        out = dict(simulate(Policy("feedback"), ["T06", "T08"], 3, 9, "cpu", True))
        np.testing.assert_allclose(out["T06"][:, :, 8:11], out["T08"][:, :, 8:11])
        self.assertTrue(np.allclose(out["T08"][0, :, 17], 0.9 * out["T08"][0, :, 13]))
        self.assertFalse(np.allclose(out["T06"][:, :, 5:8], out["T08"][:, :, 5:8]))

    def test_terminal_and_score(self):
        x = np.zeros((100, 3, 26))
        x[:, :, 3] = 1
        x[89, 0, 4] = 1
        x[90:, 1, 0] = 0.31
        x[89:, 2, 0] = 0.31
        a, b, c = report(x, 0)
        self.assertEqual(a["active_s"], 1.8)
        self.assertEqual(a["pass30"], 0)
        self.assertEqual(b["pass30"], 1)
        self.assertEqual(b["longest_s"], 1.8)
        self.assertEqual(c["pass30"], 0)
        self.assertEqual(c["pass35"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            record(path, "T01", x[:12], True)
            self.assertTrue((path / "episodes.csv").exists())

    def test_known_geometry_and_reset(self):
        e = Filming(8, "cpu", 77, 10, (1,))
        torch.testing.assert_close(
            box_features(e.box), e.u.pos - e.ref, atol=1e-6, rtol=1e-6
        )
        e.transition(torch.zeros(8, 4))
        e.reset(torch.arange(8) < 4)
        self.assertTrue((e.age[:4] == 0).all())
        self.assertTrue((e.age[4:] == 1).all())

    def test_calibration(self):
        ref = torch.ones(20, 2)
        meas = ref * torch.tensor([0.9, 1.1])
        meas[0] *= 2
        torch.testing.assert_close(fit_gain(meas, ref), torch.tensor([0.9, 1.1]))
        f = BoxFilter(1.0)
        x = torch.ones(3, 4) * 0.1
        mask = torch.ones(3, dtype=torch.bool)
        f(x, mask)
        f.reset(mask)
        torch.testing.assert_close(f(x * 2, mask), x * 2)

    def test_policy(self):
        m = Policy("feedback")
        self.assertEqual(m(torch.zeros(1, 13)).shape, (1, 4))
        for arm in ("clean", "frame", "episode"):
            e = CameraTraining(8, "cpu", 91, 10, FOLLOW, arm)
            batch, _, _ = collect(e, m, 15)
            stats = update(
                m, torch.optim.Adam(m.parameters()), batch, dict(epochs=1, batch=32)
            )
            self.assertTrue(np.isfinite(list(stats.values())).all())


if __name__ == "__main__":
    unittest.main()
