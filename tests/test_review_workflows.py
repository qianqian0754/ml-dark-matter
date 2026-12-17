"""Checks for reviewer input validation and result comparison."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cdm_sidm import PROJECT
from cdm_sidm.evaluation.metrics import METRICS
from cdm_sidm.models import MODELS
from scripts.compare_results import compare
from scripts.download_data import SOURCE_URL, verify_dataset
from scripts.reproduce_pretrained import check_original_rf, preflight


class ReviewerInputs(TestCase):
    def test_dataset_verified_in_place_or_rejected(self):
        payload = b'test data'
        pin = dict(bytes=len(payload), archived_source_sha256=sha256(payload).hexdigest())
        with TemporaryDirectory() as tmp, patch('scripts.download_data.RAW', pin):
            path = Path(tmp) / 'local copy.pkl'
            with self.assertRaisesRegex(ValueError, SOURCE_URL):
                verify_dataset(path)
            path.write_bytes(payload)
            self.assertEqual(verify_dataset(path), path.resolve())
            for invalid, error in ((b'partial', 'size mismatch'), (b'TEST DATA', 'SHA-256 mismatch')):
                path.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, error):
                    verify_dataset(path)
                self.assertEqual(path.read_bytes(), invalid)

    def test_output_and_rf_preflight(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with self.assertRaisesRegex(ValueError, '--rf-fits'):
                check_original_rf(root)
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                preflight(PROJECT / 'results' / 'test', (), 'cpu', smoke=True, population='both')
            with self.assertRaisesRegex(ValueError, 'disjoint'):
                preflight(root, (root / 'fixture.pkl',), 'cpu', smoke=True, population='heldout')
            preflight(root / 'outputs', (root / 'fixture.pkl',), 'cpu', smoke=True, population='development')


class ResultComparison(TestCase):
    def test_match_differences_bad_models_and_tolerance(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            reference, actual = (Path(tmp) / filename for filename in ('reference.csv', 'actual.csv'))

            def write(path, rows, fields=METRICS):
                with path.open('w', newline='') as stream:
                    csv.writer(stream).writerows([('model', *fields), *rows])

            rows = [(model, *([1.0] * len(METRICS))) for model in MODELS]
            write(reference, rows)
            write(actual, rows[::-1])
            self.assertEqual(compare(reference, actual, atol=0), 0)
            changed = [(rows[0][0], 1.1, *rows[0][2:]), *rows[1:]]
            write(actual, changed)
            self.assertEqual(compare(reference, actual), 0)
            self.assertEqual(compare(reference, actual, atol=.01), 1)
            self.assertEqual(compare(reference, actual, rtol=.11), 0)
            for malformed in (rows[:-1], [*rows, rows[0]],
                              [(rows[0][0], 'nan', *rows[0][2:]), *rows[1:]]):
                write(actual, malformed)
                with self.assertRaises(ValueError):
                    compare(reference, actual)
            write(actual, rows, METRICS[:-1])
            with self.assertRaisesRegex(ValueError, 'missing columns'):
                compare(reference, actual)
