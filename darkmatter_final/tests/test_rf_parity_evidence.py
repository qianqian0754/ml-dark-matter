from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from darkmatter_final.artifacts.provenance import csv_records, verify_output
from darkmatter_final.experiments.model_artifacts import density_digest, rf_parity, rf_reference
from darkmatter_final.io import digest, read_json


class RFParityEvidenceTests(TestCase):
    def test_mismatch_records_numerical_differences_and_still_fails(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            fit=root/'fit'
            bundle=root/'bundle'
            for folder in (fit,bundle):
                folder.mkdir()
                (folder/'completion.json').write_text('{}\n')
            rows=[11,12]
            reference=np.ones((2,3,100,100),dtype=np.float64)
            path=root/'predictions.npz'
            np.savez(path,row=rows,random_forest=reference)
            archive=dict(rows=dict(outer=rows),decoded_sha256=density_digest(reference),
                         archive=dict(root='benchmark_v1',relative_path=path.name,bytes=path.stat().st_size,
                                      sha256=digest(path)))
            np.testing.assert_array_equal(rf_reference(archive,root),reference)
            source=SimpleNamespace(smoke=False,maps=np.ones((2,4,100,100)),
                                   roles=lambda *_:dict(outer=np.arange(2)))
            prediction=reference.copy()
            prediction[1,0,0,1]=2.
            output=root/'parity'
            with (patch('darkmatter_final.experiments.model_artifacts.check_bundle',
                        return_value={'members':{'rf':{'0':archive}}}),
                  patch('darkmatter_final.experiments.model_artifacts.open_fit',
                        return_value=({'config':{}},{'checkpoint_sha256':'fixture'},None)),
                  patch('darkmatter_final.experiments.model_artifacts.forecast_classical',return_value=prediction)):
                with self.assertRaisesRegex(ValueError,'requires --reference-root'):
                    rf_parity(source,bundle,0,fit,output)
                with self.assertRaisesRegex(ValueError,'Exact RF development parity failed'):
                    rf_parity(source,bundle,0,fit,output,reference_root=root)
            verify_output(output)
            report=read_json(output/'parity.json')
            self.assertFalse(report['passed'])
            self.assertEqual(report['reference_archive_sha256'],digest(path))
            self.assertEqual(report['discrepancies']['changed_pixels'],1)
            self.assertEqual(report['discrepancies']['changed_rows'],1)
            self.assertAlmostEqual(report['discrepancies']['max_abs_log10_error_dex'],np.log10(2))
            by_row=csv_records(output/'per_projection.csv')
            self.assertEqual([(r['row'],r['changed_pixels']) for r in by_row],[('11','0'),('12','1')])
