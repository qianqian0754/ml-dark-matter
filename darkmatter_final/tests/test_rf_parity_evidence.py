from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from darkmatter_final.artifacts.provenance import csv_records, verify_output
from darkmatter_final.experiments.model_artifacts import density_digest, rf_parity, rf_reference
from darkmatter_final.experiments.rf_numerical import POLICY, _metric_pass
from darkmatter_final.io import digest, read_json


class RFParityEvidenceTests(TestCase):
    def test_reference_hash_and_projection_order_are_separate_checks(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            path=root/'predictions.npz'
            prediction=np.ones((2,3,100,100))
            np.savez(path,row=[12,11],random_forest=prediction)
            descriptor=dict(root='benchmark_v1',relative_path=path.name,bytes=path.stat().st_size,sha256='0'*64)
            archive=dict(rows=dict(outer=[11,12]),decoded_sha256=density_digest(prediction),archive=descriptor)
            with self.assertRaisesRegex(ValueError,'differs from the pin'):
                rf_reference(archive,root)
            descriptor['sha256']=digest(path)
            with self.assertRaisesRegex(ValueError,'row identities differ'):
                rf_reference(archive,root)

    def test_metric_gate_checks_each_native_metric(self):
        metrics={key:dict(absolute_difference=limit) for key,limit in POLICY['metric_abs_difference_limits'].items()}
        self.assertTrue(_metric_pass(metrics))
        metrics['central_density_contrast_mae_pp']['absolute_difference']=1.01e-8
        self.assertFalse(_metric_pass(metrics))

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
