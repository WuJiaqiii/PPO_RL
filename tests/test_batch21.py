import unittest
import torch
import tempfile
from pathlib import Path
from batch21.runner import settings, report
from batch21.evaluate import Clock, evaluate
from batch21.scene import LongCampaign, Flight, conditions
from follow.evaluate import write
from follow.batch18.control import Residual

CONFIG = "configs/ablation/b21.yaml"


class Batch21(unittest.TestCase):
    def setUp(self):
        self.c, self.base = settings(CONFIG, True)
        self.p = self.c["long_range"]

    def test_protocol(self):
        c, base = settings(CONFIG)
        p = c["long_range"]
        self.assertEqual(len(conditions(p)), 8)
        self.assertEqual(p["windows_s"], [120, 300])
        self.assertEqual(base["world"]["camera"]["min_px"], 2)
        self.assertEqual(base["world"]["max_error"], 130)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "bad.yaml"
            f.write_text(
                "extends: "
                + str(Path(CONFIG).resolve())
                + "\nlong_range:\n  native: [150]\n"
            )
            with self.assertRaisesRegex(ValueError, "native depths"):
                settings(f)

    def test_paired_sensor_profiles(self):
        blocks = [("F7-start", k, d) for k, d in conditions(self.p)]
        e = LongCampaign(self.c, self.base, blocks, 501, "cpu")
        e.observe()
        self.assertTrue(e.visible.all())
        torch.testing.assert_close(e.sensed, e.box)
        torch.testing.assert_close(
            e.sensed[:, 2] * 1920, 288 / e.initial_depth, atol=2e-5, rtol=1e-5
        )
        for v in [
            e.u.vel,
            e.u.drag,
            e.ref,
            e.u.rot,
            e.delays,
            e.u.mass_ratio,
            e.box[:, :2],
        ]:
            chunk = v.chunk(len(blocks))
            for x in chunk[1:]:
                torch.testing.assert_close(x, chunk[0], atol=3e-5, rtol=0)
        self.assertTrue((e.u.pos[:, 0] > -1500).all())
        e.u.pos[:, 0] = e.ref[:, 0] + e.gap - 160
        e.measure()
        self.assertTrue((e.visible == (e.min_pixels == 1)).all())
        self.assertEqual(self.base["world"]["camera"]["min_px"], 2)

    def test_acquisition_and_windows(self):
        clock = Clock(self.p, torch.zeros(5, dtype=torch.long))
        # Late entry on last eligible tick, one late failure, timeout,
        # early failure, and a trajectory that recovers after a brief lapse.
        z = torch.zeros(5)
        for t in range(1, 251):
            good = torch.tensor([t > 50, True, False, True, not (60 <= t < 65)])
            bad = torch.tensor([False, t == 151, False, t == 49, False])
            clock.update(good, z, bad, bad.long() * 5, z, z)
        r = clock.metrics()
        self.assertEqual(r["acquired"].tolist(), [True, True, False, False, True])
        self.assertEqual(r["success_2"].tolist(), [True, True, False, False, True])
        self.assertEqual(r["success_3"].tolist(), [True, False, False, False, True])
        self.assertEqual(r["valid_frames_2"].tolist(), [100, 100, 0, 0, 100])
        self.assertEqual(r["recoveries_3"][-1].item(), 1)
        self.assertAlmostEqual(r["longest_bad_s_3"][-1].item(), 0.10, places=5)
        self.assertEqual(r["failure"][3].item(), 5)
        self.assertFalse(r["fixed_success"][2].item())

    def test_no_clock_restart(self):
        clock = Clock(self.p, torch.zeros(1, dtype=torch.long))
        for i in range(1, 251):
            z = torch.zeros(1)
            clock.update(
                torch.tensor([not (51 <= i <= 61)]), z, z.bool(), z.long(), z, z
            )
        r = clock.metrics()
        self.assertFalse(r["success_2"].item())
        self.assertTrue(r["success_3"].item())
        self.assertEqual(r["acquired_s"].item(), 1.0)

    def test_partial_reset(self):
        e = LongCampaign(
            self.c, self.base, [("train", "ideal", 200)], 13, "cpu", "train"
        )
        s = Flight(self.c, e)
        for i in range(4):
            s.actor()
            s.transition(s.delta)
        keep = e.index % 2 == 0
        before = s.actor().clone()
        pos = e.u.pos.clone()
        s.reset(~keep)
        torch.testing.assert_close(e.u.pos[keep], pos[keep])
        torch.testing.assert_close(s.actor()[keep], before[keep])
        torch.testing.assert_close(e.u.pos[~keep], e.initial["pos"][~keep])
        self.assertEqual(s.s.ctrl.age[~keep].sum().item(), 0)
        self.assertEqual(e.buffer[:, ~keep].abs().sum().item(), 0)
        s.actor()
        s.transition(s.delta)
        torch.testing.assert_close(e.ref, e.start + e.paths[e.age, e.path_index])

    def test_residual_pairing(self):
        self.c["campaign"].update(families=["retain"], unseen=["shifted"])
        self.p.update(native=[100], ideal=[100, 250], progress_s=10)
        models = {"F7-start": None, "zero": Residual(self.c)}
        rows = evaluate(self.c, self.base, models, self.p["seeds"][0], "cpu")
        half = len(rows) // 2
        for a, b in zip(rows[:half], rows[half:]):
            self.assertEqual(dict(a, model="zero"), b)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / f'episodes_{self.p["seeds"][0]}.csv'
            write(out, rows)
            report(root, self.c, models)
            write(out, rows[1:])
            with self.assertRaises(ValueError):
                report(root, self.c, models)
