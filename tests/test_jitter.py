import unittest
import torch
from batch26 import setup
from follow.scene import LongCampaign
from follow.evaluate import evaluate


class Jitter(unittest.TestCase):
    def test_measurement_only(self):
        config = setup("preview",0)
        config["backend"] = "torch"
        def create(sigma):
            return LongCampaign(dict(config,center_sigma_px=sigma),
                                [("preview","ideal",150)],426101,"cpu")
        exact, jitter, repeat = create(0.), create(.25), create(.25)
        action = torch.zeros(exact.n,4)
        for _ in range(3):
            self.assertTrue(torch.equal(exact.box, jitter.box))
            self.assertTrue(torch.equal(exact.sensed, exact.box))
            self.assertTrue(torch.equal(repeat.sensed, jitter.sensed))
            self.assertFalse(torch.equal(jitter.sensed, exact.sensed))
            self.assertTrue(torch.equal(jitter.sensed[:,2:], exact.sensed[:,2:]))
            for scene in (exact, jitter, repeat):
                scene.transition(action)

    def test_metrics_do_not_change_scoring(self):
        c = setup("preview",.25)
        c.update(backend="torch",campaign=dict(families=["retain"],unseen=[]))
        c["long_range"].update(native=[10],ideal=[],samples=1,acquire_s=3,windows_s=[2])
        def score(quality):
            return evaluate(dict(c,quality=quality),{"preview":None},426101,"cpu")
        a,b = score(False),score(True)
        for original,extra in zip(a,b):
            self.assertGreater(extra.pop("body_rate_rms"),0)
            self.assertGreater(extra.pop("command_delta_rms"),0)
            self.assertEqual(original,extra)
