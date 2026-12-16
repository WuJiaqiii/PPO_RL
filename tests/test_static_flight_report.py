import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.report_static_flight import rows_and_metrics, frames_manifest, main


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = dict(reference_m=[0,0,10], min_duration_s=1,
                        max_gap_s=.1, max_position_error_m=.5,
                        max_speed_mps=.5, max_tilt_deg=15, max_thrust_load_g=1.5)
        self.trace = [dict(time_s=i/10, reference_m=[0,0,10], position_m=[0,0,10],
                           velocity_mps=[0,0,0], tilt_deg=0, thrust_load_g=1,
                           actor_action=[0,0,0,0]) for i in range(11)]

    def test_metrics_stationary(self):
        rows,m=rows_and_metrics(self.cfg,self.trace,10)
        self.assertEqual(len(rows),11)
        self.assertTrue(m['pass'])
        self.assertEqual(m['position_error_p95_sample_m'],0)
        self.assertAlmostEqual(m['endpoint_qualified_interval_fraction'],1)
        self.assertAlmostEqual(m['longest_endpoint_qualified_interval_s'],1)
        self.assertEqual(m['sample_cadence']['out_of_tolerance_intervals'],0)
        self.assertEqual(m['mean_action_step_change_l2'],0)

    def test_failed_interval(self):
        self.trace[5]['position_m']=[1,0,10]
        _,m=rows_and_metrics(self.cfg,self.trace)
        self.assertFalse(m['pass'])
        self.assertAlmostEqual(m['endpoint_qualified_interval_fraction'],.8)
        self.assertAlmostEqual(m['longest_endpoint_qualified_interval_s'],.4)

    def test_gap_not_counted(self):
        self.trace[5]['time_s']+=.05
        _,m=rows_and_metrics(self.cfg,self.trace,10)
        self.assertFalse(m['complete'])
        self.assertLess(m['endpoint_qualified_interval_fraction'],1)
        self.assertEqual(m['sample_cadence']['out_of_tolerance_intervals'],2)

    def test_partial_actions(self):
        self.trace[3].pop('actor_action')
        with self.assertRaises(ValueError): rows_and_metrics(self.cfg,self.trace)

    def test_invalid_actions(self):
        self.trace[3]['actor_action']=[0,0,0,2]
        with self.assertRaises(ValueError): rows_and_metrics(self.cfg,self.trace)

    def test_optional_actions(self):
        for row in self.trace: row.pop('actor_action')
        _,m=rows_and_metrics(self.cfg,self.trace)
        self.assertFalse(m['actor_actions_recorded'])
        self.assertNotIn('mean_action_step_change_l2',m)

    def test_invalid_cadence(self):
        with self.assertRaises(ValueError): rows_and_metrics(self.cfg,self.trace,0)

    def test_moving_reference_rejected(self):
        self.trace[3]['reference_m']=[1,0,10]
        with self.assertRaises(ValueError): rows_and_metrics(self.cfg,self.trace)

    def manifest(self):
        from PIL import Image
        entries=[]
        for i in range(11):
            file=self.root/f'frame_{i}.png'
            Image.new('RGB',(64,48),(i*10,20,30)).save(file)
            entries.append(dict(time_s=i/10,path=file.name))
        manifest=self.root/'frames.json'
        manifest.write_text(json.dumps(entries))
        return manifest,entries

    def test_frames_gap(self):
        path,entries=self.manifest()
        entries[5]['time_s']+=.04
        path.write_text(json.dumps(entries))
        with self.assertRaises(ValueError): frames_manifest(path,0,1,10)

    def test_frames_incomplete(self):
        path,entries=self.manifest()
        path.write_text(json.dumps(entries[4:]))
        with self.assertRaises(ValueError): frames_manifest(path,0,1,10)

    def test_frames_duplicate(self):
        path,entries=self.manifest()
        entries[1]['path']=entries[0]['path']
        path.write_text(json.dumps(entries))
        with self.assertRaises(ValueError): frames_manifest(path,0,1,10)

    def test_cli_plots_video_no_overwrite(self):
        if not shutil.which('ffmpeg'): self.skipTest('ffmpeg not available')
        cfg=self.root/'config.json'; trace=self.root/'trace.json'; out=self.root/'out'
        cfg.write_text(json.dumps(self.cfg)); trace.write_text(json.dumps(self.trace))
        manifest,_=self.manifest()
        args=['--config',str(cfg),'--trace',str(trace),'--out',str(out),'--frames-manifest',str(manifest),'--fps','10']
        self.assertEqual(main(args),0)
        for filename in ('metrics.json','trace.csv','trajectory_3d.png','time_series.png','recorded_actions.png','camera_recording.mp4','frames_used.csv'):
            self.assertGreater((out/filename).stat().st_size,0)
        report=json.loads((out/'metrics.json').read_text())
        self.assertEqual(report['video']['frame_count'],11)
        with self.assertRaises(FileExistsError): main(args)
