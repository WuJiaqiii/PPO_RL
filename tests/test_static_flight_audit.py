import unittest
from scripts.audit_static_flight import audit


class StaticFlightAuditTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(reference_m=[0,0,10], min_duration_s=2,
                        max_gap_s=1, max_position_error_m=0.5,
                        max_speed_mps=0.5, max_tilt_deg=15, max_thrust_load_g=1.5)
        self.trace = [dict(time_s=t, reference_m=[0,0,10], position_m=[0,0,10],
                           velocity_mps=[0,0,0], tilt_deg=0, thrust_load_g=1)
                      for t in range(3)]

    def test_stationary(self):
        result = audit(self.cfg, self.trace)
        self.assertTrue(result['pass'])
        self.assertEqual(result['position_rmse_m'], 0)

    def test_violations(self):
        self.trace[1].update(position_m=[1,0,10], velocity_mps=[1,0,0],
                             tilt_deg=20, thrust_load_g=2)
        result = audit(self.cfg, self.trace)
        self.assertFalse(result['pass'])
        self.assertTrue(all(v['count'] == 1 for v in result['violations'].values()))

    def test_short(self):
        self.assertFalse(audit(self.cfg, self.trace[:2])['complete'])

    def test_gap(self):
        self.trace[2]['time_s'] = 3
        self.assertFalse(audit(self.cfg, self.trace)['complete'])

    def test_duplicate(self):
        self.trace[1]['time_s'] = 0
        with self.assertRaises(ValueError):
            audit(self.cfg, self.trace)

    def test_nonfinite(self):
        self.trace[1]['tilt_deg'] = float('nan')
        with self.assertRaises(ValueError):
            audit(self.cfg, self.trace)

    def test_moving_reference_rejected(self):
        self.trace[1]['reference_m'] = [1,0,10]
        with self.assertRaises(ValueError):
            audit(self.cfg, self.trace)
