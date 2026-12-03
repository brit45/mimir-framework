import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

MODULE = Path(__file__).resolve().parents[1]/'tools/import_bodyparts3d.py'
spec = importlib.util.spec_from_file_location('bodyparts_import', MODULE)
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)

class AtlasImportTests(unittest.TestCase):
    def test_muscle_and_bone_subdivisions_keep_their_tissue(self):
        for label in ['muscle organ','zone of muscle organ','head of muscle organ']:
            self.assertEqual(importer.classify([(1,label,'FMA0')])[1], 'Muscle')
        self.assertEqual(importer.classify([(1,'zone of bone organ','FMA0')])[1], 'Bone')
        self.assertEqual(importer.classify([(1,'hair of head','FMA0')])[0], 'hair')

    def test_source_mirrors_are_imported_without_synthetic_mirroring_or_decimation(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source';output=Path(directory)/'output';source.mkdir()
            (source/'elements.tsv').write_text('concept id\tname\telement file id\n'
                'FMA0\tmuscle organ\tFJ1\nFMA0\tmuscle organ\tFJ1M\n'
                'FMA1\tright muscle\tFJ1\nFMA2\tleft muscle\tFJ1M\n')
            with zipfile.ZipFile(source/'isa_BP3D_4.0_obj_99.zip','w') as archive:
                for identifier,sign in [('FJ1',-1),('FJ1M',1)]:
                    archive.writestr('atlas/'+identifier+'.obj',
                        f'v {sign*100} 0 100\nv {sign*110} 0 110\nv {sign*100} 10 110\nf -3 -2 -1\n')
            importer.import_atlas(source,output)
            metadata=json.loads((output/'atlas.json').read_text())
            self.assertEqual({p['id'] for p in metadata['parts']},{'FJ1','FJ1M'})
            self.assertEqual(metadata['triangles'],2)
            self.assertFalse(metadata['additional_polygon_reduction'])
            self.assertEqual(metadata['packed_bytes'],(output/'meshes.bin').stat().st_size)
            self.assertTrue(all(p['tissue']=='Muscle' for p in metadata['parts']))
            self.assertIn('CC Attribution 4.0',(output/'NOTICE.txt').read_text())
            importer.import_atlas(source,output)
            self.assertEqual(json.loads((output/'atlas.json').read_text())['triangles'],2)

    def test_invalid_obj_indices_are_rejected(self):
        with self.assertRaises(ValueError):
            importer.parse_obj(b'v 0 0 0\nf 1 2 3\n')

if __name__=='__main__':
    unittest.main()
