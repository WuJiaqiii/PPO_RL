import unittest
from batch25 import protocol, VARIANTS, summarize
from audit24 import paired


class Filters(unittest.TestCase):
    def test_frozen(self):
        for name in VARIANTS:
            c = protocol("pilot", 8, name)
            self.assertEqual(c["speed_plan"][name], [7.,.4,7.15,2.,5.])
            self.assertEqual(c["control"]["accel_tau"], .04 if name in ("accel_fast","both_fast") else .08)
            self.assertEqual(c["control"]["disturbance_tau"], .1 if name in ("load_fast","both_fast") else .2)

    def test_pairing(self):
        rows = [dict(model=m,seed=1,profile="ideal",depth=250,family="load",slot=0,
                     start="rest",success_60=1,rmse_60=.3,over_s=0,peak_speed=7,
                     acquired_s=50) for m in VARIANTS]
        rows[2]["rmse_60"] = .2
        result = list(summarize(rows,60))
        self.assertAlmostEqual(result[4]["delta_rmse"],-.1)
        for invalid in [rows[:-1],rows+rows]:
            with self.assertRaises(ValueError):
                list(summarize(invalid,60))
        with self.assertRaises(ValueError):
            list(paired({1:{}},{}))
