#!/usr/bin/env python3
"""Offline checks of provenance, applicability and safe database queries."""
import copy
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('biology_db', ROOT/'tools/biology_db.py')
bio = importlib.util.module_from_spec(spec); spec.loader.exec_module(bio)

class BiologyDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'rules.sqlite3'
        self.doc, self.digest = bio.load_catalog()

    def invalid(self, mutate):
        data = copy.deepcopy(self.doc); mutate(data)
        path = Path(self.tmp.name)/'bad.json'; path.write_text(json.dumps(data))
        with self.assertRaises(ValueError): bio.build(path, self.path)
        self.assertFalse(self.path.exists(), 'Invalid catalog must never publish a database')

    def test_rebuild_and_relational_integrity(self):
        counts = bio.build(output=self.path)
        with bio.connect(self.path) as db:
            self.assertEqual(counts['rules'], len(self.doc['rules']))
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(), [])
            self.assertEqual(dict(db.execute('SELECT key,value FROM metadata'))['catalog_sha256'], self.digest)
            for r in bio.search(db):
                self.assertEqual({s['id'] for s in r['sources']}, set(r['source_ids']))
                self.assertEqual(r['engine_status'], 'reference_only')
                self.assertTrue(r['conditions'] and r['limitations'] and r['scope'])
            with self.assertRaises(sqlite3.OperationalError): db.execute('DELETE FROM rules')
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError): bio.build(output=self.path)
        self.assertEqual(self.path.read_bytes(), original)
        other = Path(self.tmp.name)/'rebuild.sqlite3'; bio.build(output=other)
        self.assertEqual(original, other.read_bytes(), 'Same JSON produces reproducible SQLite bytes')

    def test_queries_keep_provenance_and_context(self):
        bio.build(output=self.path)
        with bio.connect(self.path) as db:
            actin = {r['id'] for r in bio.search(db, entity='actin')}
            self.assertIn('animal_cytokinesis', actin); self.assertIn('muscle_filaments', actin)
            self.assertEqual([r['id'] for r in bio.search(db, 'ÉPITHÉLIAUX')], ['epithelial_packing'])
            self.assertEqual(len(bio.search(db, category='vitamins')), 4)
            self.assertEqual(bio.search(db, "' OR 1=1 --"), [])
            self.assertEqual(bio.search(db, '%'), [])
            self.assertEqual(bio.search(db, entity='missing'), [])
            self.assertEqual([r['id'] for r in bio.search(db, taxon=9031)], ['chick_villification'])
            self.assertEqual(bio.search(db, taxon=999999), [])
            turnover = bio.search(db, entity='adipocyte', scope='Homo sapiens')[0]
            self.assertEqual(turnover['id'], 'adipocyte_turnover')
            self.assertIn('mature', turnover['limitations'])
            m = turnover['quantitative_parameters'][0]
            self.assertEqual(m['unit'], 'year^-1'); self.assertIsNone(m['uncertainty'])
            self.assertEqual(m['simulation_use'], 'disabled_requires_contextual_calibration')
            self.assertEqual(bio.search(db, entity='folate')[0]['quantitative_parameters'], [])

    def test_invalid_references_and_duplicates_rejected(self):
        self.invalid(lambda d:d['rules'][0]['source_ids'].append('invented'))
        self.invalid(lambda d:d['entities'].append(d['entities'][0]))
        self.invalid(lambda d:d['rules'][0]['participants'].append({'entity':'absent','role':'subject'}))

    def test_inventions_and_unitless_values_rejected(self):
        self.invalid(lambda d:d['rules'][0].update(evidence='ai_guess'))
        self.invalid(lambda d:d['rules'][0].update(engine_status='enabled'))
        self.invalid(lambda d:d['rules'][0].update(quantitative_parameters=[{'value':42,'source_id':'cell_cycle'}]))
        self.invalid(lambda d:d['rules'][0].update(scope=''))
        self.invalid(lambda d:d['rules'][0]['applicability'].update(automatic_applicability=True))

    def test_lifecycle_graph_preserves_subjects_and_terminal_state(self):
        bio.build(output=self.path)
        graph = self.doc['lifecycle_graph']
        stages = {s['id']:s for s in graph['stages']}
        transitions = {t['id']:t for t in graph['transitions']}
        self.assertTrue(stages['death']['terminal'])
        self.assertTrue(stages['aging']['concurrent'])
        self.assertEqual(set(transitions['fertilization']['from_stages']), {'oocyte_secondary','sperm'})
        self.assertTrue(transitions['fertilization']['requires_all_source_stages'])
        for key in ('fertilization','offspring'):
            self.assertTrue(transitions[key]['creates_new_subject'])
            self.assertTrue(transitions[key]['preserves_parent'])
        self.assertEqual(transitions['parent_continues']['to_stage'],'mature')
        for t in graph['transitions']:
            self.assertNotIn('death',t['from_stages'])
            self.assertFalse(t['automatic'])
            if t['to_stage']=='death':
                self.assertTrue(all(stages[x]['subject_level']=='organism' for x in t['from_stages']))
        # Check that every requested organism stage is reachable from the zygote.
        reachable={'zygote'}
        for _ in stages:
            for t in graph['transitions']:
                if set(t['from_stages']) <= reachable:reachable.add(t['to_stage'])
        self.assertTrue({'implantation','fetus','birth','neonate','juvenile','mature','reproducing','aging','death'} <= reachable)
        with bio.connect(self.path) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM lifecycle_stages').fetchone()[0],len(stages))
            self.assertEqual(db.execute('SELECT count(*) FROM lifecycle_transitions').fetchone()[0],len(transitions))
            self.assertTrue(db.execute('SELECT count(*) FROM transition_rules').fetchone()[0])

    def test_invalid_lifecycle_transitions_rejected(self):
        self.invalid(lambda d:d['lifecycle_graph']['transitions'][0].update(to_stage='invented'))
        self.invalid(lambda d:d['lifecycle_graph']['transitions'][0].update(automatic=True))
        self.invalid(lambda d:d['lifecycle_graph']['transitions'][0].update(from_stages=['death']))
        self.invalid(lambda d:d['lifecycle_graph']['transitions'][0].update(to_stage='death'))

    def test_ambiguous_json_rejected(self):
        path=Path(self.tmp.name)/'duplicate.json'
        path.write_text('{"schema_version":1,"schema_version":2}')
        with self.assertRaises(ValueError):bio.load_catalog(path)
        self.invalid(lambda d:d.update(schema_version=True))

    def test_failed_rebuild_preserves_database(self):
        bio.build(output=self.path); original=self.path.read_bytes()
        path=Path(self.tmp.name)/'bad.json'; path.write_text('{}')
        with self.assertRaises(ValueError):bio.build(path,self.path,force=True)
        self.assertEqual(self.path.read_bytes(),original)

if __name__ == '__main__':unittest.main()
