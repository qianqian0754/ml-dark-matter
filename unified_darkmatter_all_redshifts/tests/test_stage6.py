import unittest

import numpy as np

from dmbench.geometry import Geometry
from dmbench.metrics import score_map
from dmbench.stage5_cv.metrics import Evaluation, METRICS
from dmbench.stage6.detail import ALPHAS, FILTER_SIGMAS, BASELINE, DetailBlend, Setting, grid, high_pass, preserve_details
from dmbench.stage6.experiment import INTERPRETATION, choose, score
from dmbench.stage6.source import FoldSource, split_halos


class Stage6Tests(unittest.TestCase):
    def setUp(self):
        self.geo = Geometry()
        rng = np.random.default_rng(433)
        self.cdm = np.exp(3 - self.geo.radius/29 + rng.normal(0,.15,(100,100)))
        self.prediction = np.stack([self.cdm**.9*(i/5+.8) for i in range(3)])

    def test_zero_alpha_is_exact_for_each_filter(self):
        base = self.prediction.astype(np.float32)
        for sigma in FILTER_SIGMAS:
            actual = preserve_details(self.cdm, base, sigma, 0.)
            self.assertEqual(actual.dtype, base.dtype)
            np.testing.assert_array_equal(actual.view(np.uint32), base.view(np.uint32))

    def test_alpha_one_has_cdm_detail_and_smoothed_base(self):
        lp, lx = np.log10(self.prediction), np.log10(self.cdm)
        for sigma in FILTER_SIGMAS:
            actual = preserve_details(self.cdm, self.prediction, sigma, 1.)
            expected_log = lp - high_pass(lp, sigma) + high_pass(lx, sigma)
            np.testing.assert_allclose(np.log10(actual), expected_log, rtol=0, atol=7e-16)

    def test_grid_positive_finite_and_channel_ordered(self):
        batch = DetailBlend(self.cdm[None], self.prediction[None])
        generated = list(batch.predictions(grid()))
        self.assertEqual(len(generated), 1+len(FILTER_SIGMAS)*(len(ALPHAS)-1))
        for _, pred in generated:
            self.assertEqual(pred.shape, (1,3,100,100))
            self.assertTrue(np.isfinite(pred).all() and (pred>0).all())
        with self.assertRaises(ValueError):
            preserve_details(self.cdm, -self.prediction, 1., .25)

    def fixture(self):
        halos = np.repeat(['z0-a','z0-b','z1-a','z1-b'],3)
        x = np.tile(self.cdm, (len(halos),1,1))
        y = np.stack([x*.8, x*.95, x*1.1],1)
        p = np.tile(self.prediction, (len(x),1,1,1))
        meta = dict(row=np.arange(len(x)), halo=halos, fold=np.zeros(len(x),dtype=int),
                    projection=np.tile([0,1,2],4), redshift=np.repeat([0.,.125],6))
        return FoldSource(np.concatenate((x[:,None],y),axis=1), meta, np.arange(len(x)), p, self.geo,
                          dict(bootstrap_seed=2026, bootstrap_samples=32), {})

    def test_halos_disjoint_and_stage5_metrics_unchanged(self):
        src = self.fixture()
        splits = split_halos(src)
        cal, val = splits['calibration'], splits['assessment']
        self.assertFalse(set(src.meta['halo'][cal]) & set(src.meta['halo'][val]))
        np.testing.assert_array_equal(np.sort(np.r_[cal,val]),src.indices)
        maps, halo, summary, _, profiles = score(src, val, (BASELINE,))
        x, y, p = src.maps[val,0], src.maps[val,1:], src.base[val]
        baseline, diag = Evaluation(x,y,src.geometry).compare(p)
        reference = score_map(x[0], y[0,0], p[0,0], src.geometry)
        for k,key in enumerate(METRICS):
            expected = baseline[0,0,k]
            if np.isnan(expected):
                self.assertIsNone(maps[0][key])
            else:
                self.assertAlmostEqual(maps[0][key],expected,places=12)
                if key in reference:
                    self.assertAlmostEqual(maps[0][key],reference[key],places=12)
        expected_bias = 100*(src.geometry.profile(p[0,0])-src.geometry.profile(y[0,0]))/src.geometry.profile(x[0])
        self.assertAlmostEqual(maps[0]['radial_bias_pp'],float(expected_bias.mean()))
        self.assertEqual(maps[0]['tv_response_pp'],diag[-1][0,0])
        self.assertEqual(len(halo), 8)
        self.assertEqual(summary[0]['n_halos'],2)
        self.assertTrue(all(k in summary[0] for k in INTERPRETATION))
        profile = [r for r in profiles if r['model']=='unet' and r['sigma']==.1]
        np.testing.assert_allclose([r['radial_bias_pp'] for r in profile], expected_bias)

    def test_selection_constraints_and_baseline_fallback(self):
        table = [dict(model=s.name,sigma='all',tv_response_error_pp=10.,
                      radial_change_mae_pp=5.,log10_mae=.07) for s in grid()]
        self.assertEqual(choose(table),BASELINE)
        table[1].update(tv_response_error_pp=7.,log10_mae=.08)
        table[2].update(tv_response_error_pp=5.,radial_change_mae_pp=5.01)
        table[3].update(tv_response_error_pp=8.)
        self.assertEqual(choose(table),grid()[3])


if __name__ == '__main__':
    unittest.main()
