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

    def test_decimal_timing(self):
        self.cfg.update(min_duration_s=0.3, max_gap_s=0.1)
        self.trace = [dict(self.trace[0], time_s=i/10) for i in range(4)]
        self.assertTrue(audit(self.cfg, self.trace)['pass'])

    def test_safety_no_rounding_tolerance(self):
        self.trace[1]['tilt_deg'] = 15.000000000001
        self.assertFalse(audit(self.cfg, self.trace)['pass'])

    def test_large_integer_rejected(self):
        self.trace[1]['tilt_deg'] = 10**400
        with self.assertRaises(ValueError):
            audit(self.cfg, self.trace)

    def test_nonfinite_derived_error(self):
        self.cfg['reference_m'] = [-1e308, 0, 10]
        for row in self.trace:
            row.update(reference_m=self.cfg['reference_m'], position_m=[1e308,0,10])
        with self.assertRaises(ValueError):
            audit(self.cfg, self.trace)

    def test_large_finite_rmse(self):
        for row in self.trace:
            row['position_m'] = [1e200, 0, 10]
        result = audit(self.cfg, self.trace)
        self.assertEqual(result['position_rmse_m'], 1e200)
        self.assertFalse(result['pass'])

    def test_weighted_rmse(self):
        self.trace[1]['position_m'] = [2,0,10]
        self.assertAlmostEqual(audit(self.cfg, self.trace)['position_rmse_m'], 2**0.5)

    def test_invalid_config(self):
        self.cfg['max_tilt_deg'] = 181
        with self.assertRaises(ValueError):
            audit(self.cfg, self.trace)


class StaticFlightCLITest(unittest.TestCase):
    def setUp(self):
        import tempfile
        import json
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = self.root / 'config.json'
        self.trace = self.root / 'trace.json'
        self.out = self.root / 'report.json'
        fixture = StaticFlightAuditTest()
        fixture.setUp()
        self.cfg.write_text(json.dumps(fixture.cfg))
        self.trace.write_text(json.dumps(fixture.trace))

    def run_cli(self, *inputs):
        from scripts.audit_static_flight import main
        return main(['--config', str(self.cfg), '--input', *map(str, inputs), '--output', str(self.out)])

    def test_valid_and_hashes(self):
        import hashlib
        import json
        self.assertEqual(self.run_cli(self.trace), 0)
        report = json.loads(self.out.read_text())
        self.assertEqual(report['schema_version'], 2)
        self.assertEqual(report['config_sha256'], hashlib.sha256(self.cfg.read_bytes()).hexdigest())
        self.assertEqual(report['reports'][0]['input_sha256'], hashlib.sha256(self.trace.read_bytes()).hexdigest())

    def test_duplicate_input(self):
        with self.assertRaises(SystemExit) as error:
            self.run_cli(self.trace, self.trace)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.out.exists())

    def test_existing_output(self):
        self.out.write_text('preserve')
        with self.assertRaises(SystemExit):
            self.run_cli(self.trace)
        self.assertEqual(self.out.read_text(), 'preserve')

    def test_duplicate_json_key(self):
        import json
        self.trace.write_text('[{"time_s": 0, "time_s": 1}]')
        self.assertEqual(self.run_cli(self.trace), 1)
        self.assertIn('duplicate JSON key', json.loads(self.out.read_text())['reports'][0]['error'])

    def test_invalid_json_constant(self):
        self.trace.write_text('[NaN]')
        self.assertEqual(self.run_cli(self.trace), 1)

    def test_missing_input_reported(self):
        import json
        self.assertEqual(self.run_cli(self.trace, self.root/'missing.json'), 1)
        report = json.loads(self.out.read_text())
        self.assertEqual(report['count'], 2)
        self.assertEqual(report['passed'], 1)

    def test_hardlink_input_rejected(self):
        import os
        alias = self.root / 'alias.json'
        os.link(self.trace, alias)
        with self.assertRaises(SystemExit):
            self.run_cli(self.trace, alias)

    def test_output_symlink_not_followed(self):
        self.out.symlink_to(self.trace)
        before = self.trace.read_bytes()
        with self.assertRaises(SystemExit):
            self.run_cli(self.trace)
        self.assertEqual(before, self.trace.read_bytes())
