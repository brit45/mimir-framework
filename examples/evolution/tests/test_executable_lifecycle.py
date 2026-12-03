#!/usr/bin/env python3
"""Exercise the actual native lifecycle and resource failure paths, without a display."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[3]
BINARY=ROOT/'build-evolution/bin/mimir_evolution'
class ExecutableLifecycleTests(unittest.TestCase):
    def run_case(self,config,duration=300):
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory);cfg=directory/'conditions.json';report=directory/'result.json'
            cfg.write_text(json.dumps(config))
            result=subprocess.run([str(BINARY),'--life-config',str(cfg),'--life-report',str(report),'--simulate',str(duration)],cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'2'},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout[-4000:])
            return json.loads(report.read_text())
    def test_birth_and_healthy_growth(self):
        d=self.run_case({})
        self.assertTrue(d['active'] and d['implanted'] and d['born'])
        self.assertTrue(d['world']['running']);self.assertGreater(d['world']['divisions'],32)
        phases=[e['phase'] for e in d['events']]
        self.assertTrue(set(range(2,12))<=set(phases))
        self.assertEqual(phases,sorted(phases))
        self.assertGreater(d['postnatal_age'],120)
        self.assertEqual(d['config']['aging_onset'],1800)
    def test_nonreceptive_surface_blocks_gestation(self):
        d=self.run_case({'receptivity':0})
        self.assertFalse(d['implanted'] or d['born'])
        self.assertEqual(d['implantation'],0)
        self.assertLessEqual(d['world']['divisions'],31)
        self.assertNotIn(7,[e['phase'] for e in d['events']])
    def test_aging_causes_vital_failure_before_requested_end(self):
        d=self.run_case({'maturity_age':10,'aging_onset':20,'aging_rate':.08})
        self.assertTrue(d['born'])
        self.assertFalse(d['world']['running'])
        self.assertLess(d['world']['time'],d['world']['requested_duration'])
        self.assertGreater(d['damage_load'],0)
        self.assertIn(12,[e['phase'] for e in d['events']])
        self.assertEqual(d['events'][-1]['phase'],13)
        self.assertEqual(d['world']['vitality'],0)
    def test_strict_ovule_does_not_activate_itself(self):
        d=self.run_case({'require_fertilization':True},30)
        self.assertEqual(d['world']['cells'],1)
        self.assertEqual(d['world']['divisions'],0)
        self.assertFalse(d['fertilized'] or d['born'])
    def test_placental_failure_prevents_birth(self):
        d=self.run_case({'placental_efficiency':0})
        self.assertTrue(d['implanted'])
        self.assertFalse(d['born'])
        self.assertEqual(d['placenta'],0)
        self.assertFalse(d['world']['running'])
if __name__=='__main__':unittest.main()
