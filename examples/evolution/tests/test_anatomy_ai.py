"""Real human simulation: native architecture learning, ablation and checkpoints."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT/'build-evolution/bin/mimir_evolution'

def networks(report):
    a=report['decision_model']['anatomy_generator']['architectures']
    return [*(a['graph'][k] for k in ['encoder','message1','message2','head']),
            a['temporal']['network'],*a['mixture']['experts'],a['mixture']['gate']]

class AnatomyAITests(unittest.TestCase):
    @classmethod
    def run_model(cls,name,duration=220,extra=(),success=True):
        report=cls.folder/(name+'.json')
        command=[str(BINARY),'--file',str(ROOT/'examples/evolution/sequences/human_program_demo.fasta'),
                 '--genetic-config',str(ROOT/'examples/evolution/genetics/human_reference_testicular.json'),
                 '--simulate',str(duration),'--life-report',str(report),*extra]
        process=subprocess.run(command,cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'2'},
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        if not success:return process
        if process.returncode:raise AssertionError(process.stdout[-5000:])
        return json.loads(report.read_text())
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='mimir-anatomy-ai-');cls.folder=Path(cls.temp.name)
        cls.checkpoint=cls.folder/'checkpoint'
        cls.initial=cls.run_model('initial',0)
        cls.trained=cls.run_model('trained',extra=['--reasoner-out',str(cls.checkpoint)])
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_all_nine_native_networks_learn_from_the_human_run(self):
        for initial,trained in zip(networks(self.initial),networks(self.trained)):
            self.assertGreater(trained['updates'],0)
            self.assertNotEqual(initial['weights_fingerprint'],trained['weights_fingerprint'])
        a=self.trained['decision_model']['anatomy_generator']['architectures']
        self.assertGreater(a['steered_cell_targets'],0)
        self.assertGreater(a['graph']['observations'],4)
        self.assertEqual(a['temporal']['network']['layers'][0][1],'GRU')
        c=a['temporal']['calibration']
        self.assertGreater(c['observations'],4)
        self.assertGreaterEqual(c['prequential_mae'],0)
        self.assertAlmostEqual(sum(a['mixture']['gate_probabilities']),1,places=5)
    def test_geometry_and_living_state_remain_feasible(self):
        self.assertTrue(self.trained['world']['running'])
        g=self.trained['decision_model']['anatomy_generator']
        for h in g['history']:self.assertLessEqual(h['cost_after'],h['cost_before']+1e-6)
        self.assertGreater(self.trained['anatomy']['layers']['nerfs_peripheriques'],0)
    def test_frozen_transfers_all_weights_without_old_observations(self):
        zero=self.run_model('loaded',0,['--decision-mode','frozen','--reasoner-in',str(self.checkpoint)])
        frozen=self.run_model('frozen',extra=['--decision-mode','frozen','--reasoner-in',str(self.checkpoint)])
        for old,new,active in zip(networks(self.trained),networks(zero),networks(frozen)):
            self.assertEqual(old['weights_fingerprint'],new['weights_fingerprint'])
            self.assertEqual(old['weights_fingerprint'],active['weights_fingerprint'])
            self.assertEqual(active['updates'],0)
        self.assertEqual(zero['decision_model']['anatomy_generator']['architectures']['graph']['observations'],0)
        self.assertGreater(frozen['decision_model']['anatomy_generator']['architectures']['graph']['observations'],0)
    def test_off_is_a_real_architecture_ablation(self):
        off=self.run_model('off',extra=['--anatomy-architectures','off'])
        a=off['decision_model']['anatomy_generator']['architectures']
        self.assertEqual(a['enabled_mask'],0)
        self.assertEqual(a['steered_cell_targets'],0)
        for n in networks(off):
            self.assertEqual(n['updates'],0);self.assertEqual(n['forward_calls'],0)
        self.assertTrue(off['world']['running'])
    def test_corrupt_semantic_contract_is_rejected(self):
        path=self.checkpoint/'anatomy/architectures/architectures.json'
        original=path.read_text();metadata=json.loads(original)
        metadata['interfaces']['graph_features'][0]='wrong_coordinate'
        try:
            path.write_text(json.dumps(metadata))
            p=self.run_model('bad',0,['--reasoner-in',str(self.checkpoint)],success=False)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('incompatible',p.stdout.lower())
        finally:path.write_text(original)
    def test_previous_anatomy_checkpoint_still_loads(self):
        legacy=self.folder/'legacy';shutil.copytree(self.checkpoint,legacy)
        path=legacy/'anatomy/anatomy.json';metadata=json.loads(path.read_text());del metadata['architectures'];path.write_text(json.dumps(metadata))
        shutil.rmtree(legacy/'anatomy/architectures')
        report=self.run_model('legacy',0,['--reasoner-in',str(legacy)])
        for original,loaded in zip(networks(self.initial),networks(report)):
            self.assertEqual(original['weights_fingerprint'],loaded['weights_fingerprint'])

if __name__=='__main__':unittest.main()
