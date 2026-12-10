import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from dmbench.geometry import Geometry
from dmbench.io import digest, read_json
from dmbench.metrics import score_map
from dmbench.npz_storage import write_npz_atomic
from dmbench.stage5.protocol import SOURCE_REVISION, compatible_sources, source_hashes
from dmbench.stage5_cv.archives import rf_forecast
from dmbench.stage5_cv.metrics import Evaluation, METRICS, SlicedWasserstein, normalized_tv
from dmbench.stage5_cv.protocol import split
from dmbench.stage5_cv.report import report, summarize
from dmbench.stage5_cv.workflow import run


class Stage5CVTests(unittest.TestCase):
    def setUp(self):
        self.geo = Geometry()
        self.x = np.exp(-(self.geo.radius/10.)**2) + .02

    def test_identical_constant_and_known_density_changes(self):
        rotated = np.roll(self.x, 2, axis=-1)
        target = np.stack((self.x, self.x*.8, rotated))[None]
        evaluation = Evaluation(self.x[None], target, self.geo)
        identical, _ = evaluation.compare(target)
        indices = [METRICS.index(k) for k in ('radial_change_mae_pp','tv_response_error_pp',
                                              'sliced_wasserstein1_px','log10_mae')]
        np.testing.assert_allclose(identical[..., indices], 0., atol=1e-12)
        identity, (_, _, central, response) = evaluation.compare(np.broadcast_to(self.x, target.shape))
        self.assertTrue(np.isnan(identity[..., 2]).all())
        np.testing.assert_array_equal(central, 0.)
        np.testing.assert_array_equal(response, 0.)
        self.assertAlmostEqual(identity[0,1,0], 20.)
        self.assertAlmostEqual(identity[0,1,-1], -np.log10(.8))
        np.testing.assert_allclose(identity[0,1,3], 0., atol=1e-10)
        self.assertAlmostEqual(normalized_tv(self.x), normalized_tv(.8*self.x))
        constant, _ = Evaluation(np.ones((1,100,100)), target, self.geo).compare(target)
        self.assertTrue(np.isnan(constant[...,1]).all())

    def test_transport_shift_smoothing_and_legacy_metric_compatibility(self):
        shifted = [np.roll(self.x, j, axis=-1) for j in (1,2,4)]
        metric = SlicedWasserstein(self.x.shape)
        target = metric.cdf(self.x)
        distances = [metric.distance(p,target) for p in shifted]
        self.assertTrue(0 < distances[0] < distances[1] < distances[2])
        smooth = gaussian_filter(self.x, 2., mode='reflect')
        self.assertGreater(metric.distance(smooth,target),0.)
        local = self.x.copy()
        local[43:47,42:46] -= .05
        local[47:51,52:56] += .05
        self.assertGreater(metric.distance(local,target),0.)
        p = np.stack(shifted)[None]
        truth = np.stack([smooth]*3)[None]
        results, _ = Evaluation(self.x[None],truth,self.geo).compare(p)
        for k in range(3):
            previous=score_map(self.x,truth[0,k],p[0,k],self.geo)
            for field in ('radial_change_mae_pp','delta_correlation','log10_mae'):
                self.assertAlmostEqual(results[0,k,METRICS.index(field)], previous[field], places=12)

    def test_formal_split_and_final_authorization_before_cache_access(self):
        values = [-1]*208 + [0]*166 + [f for f in range(1,5) for _ in range(167)]
        n = len(values)
        meta = dict(row=np.arange(3*n), halo=np.repeat(np.arange(n),3),
                    fold=np.repeat(values,3), projection=np.tile([0,1,2],n))
        spec = dict(folds=list(range(5)), seed=433, inner_fractions=[.7,.15,.15],
                    inner_fold_by_outer=[1,2,3,4,0], final_inner_fold=1)
        outer = []
        for fold in range(5):
            groups = split(meta,spec,fold,False)
            for name,ix in groups.items():
                self.assertTrue(np.all(meta['fold'][ix]>=0))
                for other,jx in groups.items():
                    if other != name:
                        self.assertFalse(set(meta['halo'][ix]) & set(meta['halo'][jx]))
            outer.extend(groups['outer'])
        self.assertEqual(len(outer),2502)
        np.testing.assert_array_equal(np.sort(outer), np.flatnonzero(meta['fold']>=0))
        final = split(meta,spec,-1,False)
        self.assertEqual(len(final['outer']),624)
        self.assertEqual(sum(len(v) for k,v in final.items() if k != 'outer'),2502)
        state = dict(mode='final', protocol_id='frozen', models=['identity'], folds={'-1':{'training': []}})
        with patch('dmbench.stage5_cv.workflow.check_plan',return_value=state), \
             patch('dmbench.stage5_cv.workflow.check_cache') as cache:
            with self.assertRaisesRegex(ValueError,'finalized selection'):
                run('missing','missing','forecast',0,None)
            cache.assert_not_called()
        with patch('dmbench.stage5_cv.report.check_plan',return_value=state), \
             patch('dmbench.stage5_cv.report.check_cache') as cache:
            with self.assertRaisesRegex(ValueError,'finalized selection'):
                report('missing','missing','wrong')
            cache.assert_not_called()

    def test_archive_order_sha_and_equal_halo_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'rf.npz'
            rows=np.asarray([12,19],dtype=np.int64)
            pred=np.broadcast_to(self.x,(2,3,100,100))
            write_npz_atomic(p,row=rows,random_forest=pred)
            entry=dict(path=str(p),checks={str(p):digest(p)})
            np.testing.assert_array_equal(rf_forecast(entry,rows),pred)
            with self.assertRaisesRegex(ValueError,'order'):
                rf_forecast(entry,rows[::-1])
            p.write_bytes(b'not the archive')
            with self.assertRaisesRegex(ValueError,'changed'):
                rf_forecast(entry,rows)
        records=[dict(model='identity',sigma='all',halo='x',**dict.fromkeys(METRICS,1.))]
        state=dict(models=['identity'],spec=dict(sliced_transport=True))
        with self.assertRaisesRegex(ValueError,'more than once'):
            summarize(records*2,state)

    def test_legacy_source_compatibility_is_exact(self):
        after=source_hashes()
        before=after | read_json(SOURCE_REVISION)['before']
        self.assertTrue(compatible_sources(before,after))
        self.assertFalse(compatible_sources(before | {'neural.py':'unexpected'},after))


if __name__ == '__main__':
    unittest.main()
