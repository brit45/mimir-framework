import importlib.util
from pathlib import Path
import tempfile
import types
import unittest

MODULE_PATH = Path(__file__).resolve().parents[1] / 'tools' / 'import_ncbi.py'
spec = importlib.util.spec_from_file_location('import_ncbi', MODULE_PATH)
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


def feature(kind, begin, end, attrs, phase='.', strand='+'):
    return dict(kind=kind, begin=begin, end=end, strand=strand,
                phase=phase, attrs=attrs, line=1)


def model(strand='+'):
    return [feature('mRNA', 0, 20, {'ID': 'rna1'}, strand=strand),
            feature('exon', 0, 6, {'Parent': ['rna1']}, strand=strand),
            feature('exon', 14, 20, {'Parent': ['rna1']}, strand=strand),
            feature('CDS', 0, 6, {'Parent': ['rna1']}, '0', strand),
            feature('CDS', 14, 20, {'Parent': ['rna1']}, '0', strand)]


class NCBIImportTests(unittest.TestCase):
    sequence = 'ATGGCTGTCCCCAGTTATAA'

    def test_positive_and_negative_splicing(self):
        for strand in ('+', '-'):
            sequence = self.sequence if strand == '+' else importer.reverse_complement(self.sequence)
            accepted, skipped = importer.convert(sequence, model(strand))
            self.assertEqual(skipped, [])
            self.assertEqual(accepted[0]['cds'], [0, 12])
            self.assertEqual(accepted[0]['exons'], [[0, 6], [14, 20]])
            self.assertEqual(accepted[0]['transcription'], 0)
            self.assertEqual(accepted[0]['translation'], 0)

    def test_split_codon_phase_is_not_trimmed(self):
        sequence = 'ATGGC' + 'GTCCCCAG' + 'TTTATAA'
        features = [feature('mRNA', 0, 20, {'ID': 'rna1'}),
                    feature('exon', 0, 5, {'Parent': ['rna1']}),
                    feature('exon', 13, 20, {'Parent': ['rna1']}),
                    feature('CDS', 0, 5, {'Parent': ['rna1']}, '0'),
                    feature('CDS', 13, 20, {'Parent': ['rna1']}, '1')]
        accepted, skipped = importer.convert(sequence, features)
        self.assertEqual(skipped, [])
        self.assertEqual(accepted[0]['cds'], [0, 12])
        features[-1]['phase'] = '0'
        self.assertEqual(importer.convert(sequence, features)[1][0]['reason'], 'inconsistent_or_partial_CDS_phase')

    def test_utr_coordinates(self):
        sequence = 'CCATGGCT' + 'GTCCCCAG' + 'TTATAAGG'
        features = [feature('mRNA', 0, 24, {'ID': 'rna1'}),
                    feature('exon', 0, 8, {'Parent': ['rna1']}),
                    feature('exon', 16, 24, {'Parent': ['rna1']}),
                    feature('CDS', 2, 8, {'Parent': ['rna1']}, '0'),
                    feature('CDS', 16, 22, {'Parent': ['rna1']}, '0')]
        accepted, skipped = importer.convert(sequence, features)
        self.assertEqual(skipped, [])
        self.assertEqual(accepted[0]['cds'], [2, 14])

    def test_unsupported_records_are_reported(self):
        for key, value, expected in [('transl_table', '3', 'genetic_code_unsupported'),
                                     ('partial', 'true', 'partial_CDS_unsupported'),
                                     ('transl_except', '(pos:1..3,aa:Sec)', 'translation_exception_unsupported')]:
            features = model()
            features[-1]['attrs'][key] = value
            accepted, skipped = importer.convert(self.sequence, features)
            self.assertFalse(accepted)
            self.assertEqual(skipped[0]['reason'], expected)

    def test_inherited_region_code_and_pseudogene(self):
        features = model() + [feature('region', 0, 20, {'transl_table': '2'})]
        accepted, skipped = importer.convert(self.sequence, features)
        self.assertEqual(skipped, [])
        self.assertEqual(accepted[0]['genetic_code'], 2)
        features = model()
        features[0]['attrs']['Parent'] = ['gene1']
        features.append(feature('gene', 0, 20, {'ID': 'gene1', 'pseudo': 'true'}))
        self.assertEqual(importer.convert(self.sequence, features)[1][0]['reason'], 'pseudogene_unsupported')

    def test_direct_gene_cds_without_mrna(self):
        features = [feature('gene', 0, 9, {'ID': 'gene1'}),
                    feature('CDS', 0, 9, {'ID': 'cds1', 'Parent': ['gene1']}, '0')]
        accepted, skipped = importer.convert('ATGGCTTAA', features)
        self.assertEqual(skipped, [])
        self.assertEqual(accepted[0]['id'], 'gene1')
        self.assertEqual(accepted[0]['exons'], [[0, 9]])

    def test_shared_children_multiple_transcripts(self):
        features = model()
        features.append(feature('mRNA', 0, 20, {'ID': 'rna2'}))
        for item in features:
            if item['kind'] in ('CDS', 'exon'):
                item['attrs']['Parent'] = ['rna1', 'rna2']
        accepted, skipped = importer.convert(self.sequence, features)
        self.assertEqual(skipped, [])
        self.assertEqual({item['id'] for item in accepted}, {'rna1', 'rna2'})

    def test_genetic_codes_and_initiation_context(self):
        self.assertEqual(importer.translate_cds('GTGGCTTAA', 11), 'MA')
        self.assertEqual(importer.translate_cds('ATATGATAA', 2), 'MW')
        self.assertEqual(importer.translate_cds('TTGCTGTAA', 1), 'ML')
        with self.assertRaisesRegex(ValueError, 'internal_stop'):
            importer.translate_cds('ATGTGATAA', 1)
        with self.assertRaisesRegex(ValueError, 'genetic_code_unsupported'):
            importer.translate_cds('ATGGCTTAA', 3)

    def test_reference_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'hors FASTA'):
            importer.convert('ATG', model())

    def test_encoded_attributes(self):
        attrs = importer.attributes('ID=rna%2C1;Parent=gene%2C1,gene2;Note=a%3Bb')
        self.assertEqual(attrs['ID'], 'rna,1')
        self.assertEqual(attrs['Parent'], ['gene,1', 'gene2'])
        self.assertEqual(attrs['Note'], 'a;b')

    def test_protein_reference_matches_and_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            fasta, gff, proteins = folder/'genome.fna', folder/'genomic.gff', folder/'protein.faa'
            fasta.write_text('>REF.1\nATGGCTTAA\n')
            gff.write_text('REF.1\tRefSeq\tCDS\t1\t9\t.\t+\t0\tID=cds1;protein_id=PROT.1\n')
            for label, reference in [('match', '>PROT.1\nMA*\n'), ('mismatch', '>PROT.1\nMF\n'), ('missing_reference', '>OTHER.1\nMA\n')]:
                proteins.write_text(reference)
                args = types.SimpleNamespace(fasta=fasta, gff3=gff, seqid='REF.1', proteins=proteins, out_dir=folder/label)
                if label == 'match':
                    report = importer.run(args)
                    self.assertEqual(report['protein_validation']['records'][0]['status'], 'match')
                else:
                    with self.assertRaisesRegex(ValueError, 'Aucun CDS'):
                        importer.run(args)
                    import json
                    report = json.loads((folder/label/'import-report.json').read_text())
                    self.assertEqual(report['protein_validation']['records'][0]['status'], label)
                    self.assertEqual(report['imported_transcripts'], 0)

    def test_multi_record_fasta_selection_and_import(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            fasta, gff = folder / 'genome.fna', folder / 'genomic.gff'
            fasta.write_text('>OTHER.1\nNNNN\n>SYNTHETIC.1 description\n' + self.sequence + '\n')
            gff.write_text('##gff-version 3\n' + '\n'.join([
                'SYNTHETIC.1\tRefSeq\tmRNA\t1\t20\t.\t+\t.\tID=rna1',
                'SYNTHETIC.1\tRefSeq\texon\t1\t6\t.\t+\t.\tParent=rna1',
                'SYNTHETIC.1\tRefSeq\texon\t15\t20\t.\t+\t.\tParent=rna1',
                'SYNTHETIC.1\tRefSeq\tCDS\t1\t6\t.\t+\t0\tParent=rna1',
                'SYNTHETIC.1\tRefSeq\tCDS\t15\t20\t.\t+\t0\tParent=rna1']) + '\n')
            report = importer.run(types.SimpleNamespace(fasta=fasta, gff3=gff, seqid='SYNTHETIC.1', out_dir=folder / 'output'))
            self.assertEqual(report['imported_transcripts'], 1)
            self.assertTrue((folder / 'output' / 'genetic-config.json').exists())
            with self.assertRaisesRegex(ValueError, 'nouveau ou vide'):
                importer.run(types.SimpleNamespace(fasta=fasta, gff3=gff, seqid='SYNTHETIC.1', out_dir=folder / 'output'))
            with self.assertRaisesRegex(ValueError, 'ambigues'):
                importer.read_fasta(fasta, 'OTHER.1')
            with self.assertRaisesRegex(ValueError, 'absente'):
                importer.read_fasta(fasta, 'SYNTHETIC')


if __name__ == '__main__':
    unittest.main()
