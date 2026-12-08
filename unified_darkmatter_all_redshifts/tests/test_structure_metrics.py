import unittest

import numpy as np

from dmbench.geometry import Geometry
from dmbench.structure_metrics import (PRIMARY, StructureEvaluator, chance_matches, detect_peaks,
    halo_metrics, high_pass, match_peaks, paired, rates, valid_region)


class StructureMetricTests(unittest.TestCase):
    def setUp(self):
        self.geo = Geometry((24,24))
        self.mask = valid_region(self.geo)

    def test_detects_isolated_peak_with_geometric_exclusions(self):
        z = np.zeros((24,24),dtype=np.float32)
        z[4,7],z[3,18],z[12,12] = .6,.9,1.
        contrast = high_pass(z)
        np.testing.assert_array_equal(detect_peaks(contrast,self.mask),[[4,7]])
        self.assertEqual(len(detect_peaks(.1*contrast,self.mask)),0)

    def test_plateau_has_deterministic_representative(self):
        c = np.zeros((24,24))
        c[4:6,5:8] = .25
        c[17,18] = .25
        np.testing.assert_array_equal(detect_peaks(c,self.mask),[[4,5],[17,18]])

    def test_one_to_one_cardinality_precedes_distance(self):
        a = np.array([[7,8],[7,10]])
        b = np.array([[7,9],[7,7]])
        m = match_peaks(a,b,1)
        self.assertEqual(set(zip(m.left,m.right)),{(0,1),(1,0)})
        np.testing.assert_array_equal(m.distance,[1,1])

    def test_fixed_tolerances(self):
        a = np.array([[4,4],[8,8]])
        b = np.array([[4,4],[9,9]])
        self.assertEqual([len(match_peaks(a,b,t).left) for t in (0,1,2,3,5)],[1,1,2,2,2])

    def test_empty_sets_and_pooled_halo_counts(self):
        np.testing.assert_array_equal(match_peaks(np.empty((0,2)),np.array([[5,5]])).left,[])
        self.assertEqual(rates(0,1,0)['peak_f1'],0)
        self.assertEqual(rates(1,0,0)['peak_precision'],0)
        self.assertIsNone(rates(0,0,0)['peak_f1'])
        h = halo_metrics([
            dict(halo='a',n_pred=0,n_true=0,n_matched=0,both_empty=1),
            dict(halo='a',n_pred=2,n_true=1,n_matched=1,both_empty=0),
            dict(halo='a',n_pred=0,n_true=1,n_matched=0,both_empty=0),
            dict(halo='b',n_pred=0,n_true=0,n_matched=0,both_empty=1),
        ])
        self.assertEqual(h['a']['peak_f1'],.5)
        self.assertEqual(h['a']['both_empty'],1)
        self.assertIsNone(h['b']['peak_f1'])
        d = list(paired(h,h,['peak_f1']))[0]
        self.assertEqual((d['difference'],d['lower_95'],d['upper_95'],d['paired_halos']),(0,0,0,1))

    def test_known_amplitude_localization_and_control(self):
        shape = self.mask.shape
        x = np.ones((1,*shape))
        y = np.ones((1,3,*shape))
        p = y.copy()
        y[:,:,5,6] = 10**.5
        p[:,:,6,6] = 10**.8
        e = StructureEvaluator(x,y,self.geo,full=True)
        r = next(r for r in e.score(p,{'halo':np.array(['a'])})
                 if (r['threshold'],r['tolerance'])==PRIMARY)
        self.assertEqual(r['n_matched'],1)
        self.assertEqual(r['localization_mean_px'],1)
        self.assertEqual(r['localization_median_px'],1)
        self.assertAlmostEqual(r['peak_log_density_mae_dex'],.3)
        self.assertGreater(r['peak_contrast_bias_dex'],0)
        self.assertEqual(r['unmatched_sidm_hit'],1)

    def test_null_is_reproducible_even_at_boundary(self):
        a = np.array([[4,4],[5,17],[18,4],[19,19]])
        first = chance_matches(a,a,self.geo,np.random.default_rng(433))
        second = chance_matches(a,a,self.geo,np.random.default_rng(433))
        self.assertEqual(first,second)
        self.assertTrue(0<=first[2]<=first[3]<=len(a))
