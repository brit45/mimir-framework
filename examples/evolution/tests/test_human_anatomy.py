"""Native sequence-conditioned anatomy, learned search, clock and checkpoints."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / 'build-evolution/bin/mimir_evolution'

class HumanAnatomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='mimir-human-anatomy-')
        cls.folder = Path(cls.temporary.name)
        cls.checkpoint = cls.folder / 'checkpoint'
        cls.adaptive = cls.run_model('human', extra=['--reasoner-out', str(cls.checkpoint)])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    @classmethod
    def run_model(cls, name, duration=220, extra=(), mode='adaptive'):
        report = cls.folder / (name + '.json')
        command = [str(BINARY), '--file', str(ROOT/'examples/evolution/sequences/human_program_demo.fasta'),
                   '--genetic-config', str(ROOT/'examples/evolution/genetics/reproductive_testicular.json'),
                   '--simulate', str(duration), '--life-report', str(report), '--decision-mode', mode, *extra]
        with (cls.folder / (name+'.log')).open('w') as output:
            result = subprocess.run(command, cwd=ROOT, env={**os.environ, 'OMP_NUM_THREADS':'2'},
                                    stdout=output, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            raise AssertionError((cls.folder/(name+'.log')).read_text()[-6000:])
        return json.loads(report.read_text())

    def test_all_requested_layers_have_generated_structures(self):
        layers = self.adaptive['anatomy']['layers']
        for name in ['arteres','veines','capillaires','nerfs_peripheriques','arborisations_neuronales',
                     'poils_cheveux','follicules','glandes_cutanees','orifices','corps_caverneux',
                     'corps_spongieux','membres_peripheriques']:
            self.assertGreater(layers[name], 0, name)
        self.assertEqual(layers['corps_caverneux'], 2)
        self.assertEqual(layers['corps_spongieux'], 1)
        self.assertGreaterEqual(self.adaptive['anatomy']['openings'], 7)
        self.assertTrue(self.adaptive['world']['running'])
        reference=self.adaptive['anatomy_reference']
        self.assertTrue(reference['available'])
        self.assertGreater(reference['parts'], 1000)
        self.assertGreater(reference['triangles'], 1000000)
        self.assertFalse(reference['additional_polygon_reduction'])

    def test_learned_proposals_are_evaluated_and_improve_the_measured_candidate(self):
        generator = self.adaptive['decision_model']['anatomy_generator']
        self.assertEqual(len(generator['input_features']), generator['input_dim'])
        self.assertGreater(generator['searches'], 0)
        self.assertGreater(generator['online_updates'], 0)
        self.assertGreater(generator['neural_proposals'], 0)
        self.assertGreater(generator['candidate_evaluations'], generator['searches']*8)
        self.assertLessEqual(generator['cost_after'], generator['cost_before']+1.e-6)
        self.assertFalse(generator['scientifically_validated_genome_to_anatomy'])
        self.assertGreater(generator['cumulative_measured_geometric_gain'], 0)
        for step in generator['history']:
            self.assertLessEqual(step['cost_after'], step['cost_before']+1.e-6)

    def test_relative_age_all_units_and_explicit_scale(self):
        config = self.folder/'age.json'
        config.write_text(json.dumps({'age_seconds_per_simulation_second':86400}))
        report = self.run_model('scaled', duration=2, extra=['--life-config', str(config)])
        age = report['age']
        self.assertAlmostEqual(age['seconds'], 172800, delta=.1)
        self.assertAlmostEqual(age['days'], 2, delta=1.e-5)
        for name in ['seconds','minutes','hours','days','months','years','formatted']:
            self.assertIn(name, age)

    def test_native_anatomical_weights_transfer_without_old_trajectory(self):
        report = self.run_model('loaded', duration=0, mode='frozen', extra=['--reasoner-in', str(self.checkpoint)])
        generator = report['decision_model']['anatomy_generator']
        original = self.adaptive['decision_model']['anatomy_generator']
        self.assertEqual(generator['weights_fingerprint'], original['weights_fingerprint'])
        self.assertEqual(generator['searches'], 0)
        self.assertEqual(generator['online_updates'], 0)

    def test_learning_changes_native_weights(self):
        initial=self.run_model('initial_weights',duration=0)['decision_model']['anatomy_generator']
        trained=self.adaptive['decision_model']['anatomy_generator']
        self.assertNotEqual(initial['weights_fingerprint'],trained['weights_fingerprint'])

    def test_declared_human_reference_accepts_the_actual_sequence_without_rewriting_it(self):
        report=self.run_model('declared_human',duration=0,extra=[
            '--file',str(ROOT/'examples/evolution/sequences/hbb_cds.fasta'),
            '--genetic-config',str(ROOT/'examples/evolution/genetics/human_reference_testicular.json')])
        self.assertEqual(report['world']['organism'],'human')
        self.assertTrue(report['anatomy_reference']['available'])

    def test_rna_and_dna_have_identical_anatomical_programmes(self):
        dna=''.join(line.strip() for line in (ROOT/'examples/evolution/sequences/human_program_demo.fasta').read_text().splitlines() if not line.startswith('>'))
        report=self.run_model('rna',extra=['--sequence',dna.replace('T','U')])
        self.assertEqual(report['anatomy']['parameters'],self.adaptive['anatomy']['parameters'])
        self.assertEqual(report['anatomy']['layers'],self.adaptive['anatomy']['layers'])

    def test_frozen_observes_without_training(self):
        report = self.run_model('frozen', mode='frozen', extra=['--reasoner-in', str(self.checkpoint)])
        generator = report['decision_model']['anatomy_generator']
        self.assertGreater(generator['searches'], 0)
        self.assertEqual(generator['online_updates'], 0)
        self.assertEqual(generator['weights_fingerprint'], self.adaptive['decision_model']['anatomy_generator']['weights_fingerprint'])

if __name__ == '__main__':
    unittest.main()
