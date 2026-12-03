#!/usr/bin/env python3
"""End-to-end checks for native decision policies and weights-only reuse."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[3]
BINARY=ROOT/'build-evolution/bin/mimir_evolution'

class DecisionPolicyTests(unittest.TestCase):
    @classmethod
    def run_model(cls,name,mode='adaptive',duration=120,checkpoint=None,export=None,success=True):
        output=cls.directory/(name+'.json')
        command=[str(BINARY),'--decision-mode',mode,'--simulate',str(duration),'--life-report',str(output)]
        if checkpoint:command+=['--reasoner-in',str(checkpoint)]
        if export:command+=['--reasoner-out',str(export)]
        process=subprocess.run(command,cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'2'},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=90)
        if not success:return process,output
        if process.returncode:raise AssertionError(process.stdout[-4000:])
        return json.loads(output.read_text())
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory(prefix='mimir-decision-test-')
        cls.directory=Path(cls.temporary.name)
        cls.checkpoint=cls.directory/'checkpoint'
        cls.trained=cls.run_model('trained',export=cls.checkpoint)
    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()
    def test_observations_and_targets_are_explicit(self):
        d=self.trained['decision_model']
        self.assertEqual(d['schema_version'],5)
        self.assertEqual((d['input_dim'],d['critic_input_dim'],d['transition_output_dim']),(27,31,6))
        self.assertEqual(len(d['input_features']),27)
        self.assertEqual(d['transition_target'],'observed_outcome_minus_prior')
        self.assertEqual(d['critic_target'],'binary_lineage_failure')
        self.assertEqual(d['initialization'],'zero_residual_no_synthetic_pretraining')
        self.assertEqual(d['short_calibration']['count']+d['long_calibration']['count'],d['reflections'])
        self.assertLess(d['reflections'],d['online_updates'])
        for k in ['short_calibration','long_calibration']:
            self.assertGreater(d[k]['count'],0)
            self.assertTrue(0<=d[k]['failure_brier']<=1)
    def test_fresh_warm_start_preserves_weights_not_old_experiment(self):
        d=self.run_model('warm_zero','frozen',0,self.checkpoint)['decision_model']
        self.assertEqual(d['weights_fingerprint'],self.trained['decision_model']['weights_fingerprint'])
        self.assertEqual(d['loaded_from'],str(self.checkpoint))
        self.assertEqual(d['memory_size'],0)
        self.assertEqual(d['pending_observations'],0)
        self.assertEqual(d['last_influence'],0)
        self.assertEqual(d['short_calibration']['count'],0)
        self.assertEqual(d['long_calibration']['count'],0)
    def test_frozen_weights_still_receive_outcome_evaluations(self):
        d=self.run_model('frozen','frozen',120,self.checkpoint)['decision_model']
        self.assertEqual(d['weights_fingerprint'],self.trained['decision_model']['weights_fingerprint'])
        self.assertGreater(d['reflections'],0)
        self.assertGreater(d['neural_forward_calls'],0)
        self.assertEqual(d['online_updates'],0)
        self.assertEqual(d['replays'],0)
    def test_rules_policy_is_an_actual_reference_without_neural_ranking(self):
        d=self.run_model('rules','rules')['decision_model']
        self.assertGreater(d['decisions'],0)
        self.assertGreater(d['rules_fallbacks'],0)
        self.assertEqual(d['neural_uses'],0)
        self.assertEqual(d['neural_forward_calls'],0)
        self.assertEqual(d['online_updates'],0)
    def test_adaptive_warm_start_can_continue_learning(self):
        d=self.run_model('adaptive_warm','adaptive',120,self.checkpoint)['decision_model']
        self.assertGreater(d['online_updates'],0)
        self.assertNotEqual(d['weights_fingerprint'],self.trained['decision_model']['weights_fingerprint'])
    def test_incompatible_semantics_are_rejected_before_simulation(self):
        bad=self.directory/'bad';bad.mkdir()
        metadata=copy.deepcopy(json.loads((self.checkpoint/'reasoning.json').read_text()))
        metadata['transition_target']='absolute_prediction_from_older_model'
        (bad/'reasoning.json').write_text(json.dumps(metadata))
        process,output=self.run_model('rejected','frozen',0,bad,success=False)
        self.assertNotEqual(process.returncode,0)
        self.assertIn('incompatible',process.stdout.lower())
        self.assertFalse(output.exists())
    def test_repeatable_fixed_sequence_experiment(self):
        again=self.run_model('again')['decision_model']
        self.assertEqual(again['weights_fingerprint'],self.trained['decision_model']['weights_fingerprint'])
        self.assertEqual(again['decisions'],self.trained['decision_model']['decisions'])
        self.assertEqual(again['short_calibration'],self.trained['decision_model']['short_calibration'])

if __name__=='__main__':unittest.main()
