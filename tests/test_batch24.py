import unittest
from batch24 import config, summarize
from batch23 import PLANS


class Validation(unittest.TestCase):
    def test_freeze(self):
        c = config("holdout",4)
        other = config("stress",8)
        other["wind_mps"] = 4
        self.assertEqual(c, other)
        a = c["speed_plan"]["reactive"].copy()
        self.assertEqual(a[1],0)
        a[1] = .4
        self.assertEqual(a,PLANS["preview"])
        self.assertNotIn(419101,c["long_range"]["seeds"])

    def test_pairs(self):
        rows = [dict(model=m, seed=1, profile="ideal", depth=250, family="load",
                     slot=0, start="rest", over_s=t, success_300=1, strict_success_300=1,
                     acquired_s=5, peak_speed=7, max_over_s=t, rmse_300=.3)
                for m,t in [("F7-start",0),("reactive",.2),("preview",0)]]
        self.assertEqual(summarize(rows,300,4)[-1]["avoided"],1)
        for invalid in (rows[:-1],rows+rows):
            with self.assertRaises(ValueError):
                summarize(invalid,300,4)
