"""Analytical checks for the frozen development evaluation and ranking."""
import unittest

import numpy as np

from dmbench.final_benchmark.archives import eligibility
from dmbench.final_benchmark.evaluate import CONFIG
from dmbench.final_benchmark.metrics import ADJACENT, METRICS, Bootstrap, Evaluation, frequency, reduce_halos
from dmbench.final_benchmark.selection import NO_MODEL, dominates, select
from dmbench.geometry import Geometry
from dmbench.io import read_json
from dmbench.stage6.padt_v2.protocol import DevelopmentMaps
from dmbench.structure_metrics import high_pass


class FinalBenchmarkTests(unittest.TestCase):
    cfg = read_json(CONFIG)

    def setUp(self):
        self.geo = Geometry()
        self.x = np.full((3,100,100),2.)
        self.y = np.stack([self.x*.9,self.x*.7,self.x*.5],axis=1)
        self.eval = Evaluation(self.x,self.y,self.geo,self.cfg['gaussian'])

    def test_perfect_prediction_has_all_zero_errors(self):
        values,channels,_,_ = self.eval.compare(self.y)
        np.testing.assert_array_equal(values,0.)
        np.testing.assert_array_equal(channels,0.)

    def test_constant_offset_and_alternating_pixels(self):
        values,_,_,_ = self.eval.compare(self.y*10.**.2)
        np.testing.assert_allclose(values[:,0:2],.2,atol=1e-8)
        np.testing.assert_allclose(values[:,2],0.,atol=1e-8)
        checker = np.indices((100,100)).sum(axis=0)%2*2-1
        p = self.y*10.**(.1*checker)
        values,_,_,_ = self.eval.compare(p)
        self.assertTrue((values[:,2]>values[:,1]).all())
        _,hf = frequency(np.log10(p)-np.log10(self.y),self.cfg['gaussian'])
        np.testing.assert_array_equal(hf,high_pass(np.log10(p)-np.log10(self.y)))
        np.testing.assert_allclose(values[:,2],np.abs(hf).mean((1,2,3),dtype=np.float64))

    def test_uniform_fields_have_defined_frequency_errors(self):
        values,channels,_,_ = self.eval.compare(self.y*.6)
        self.assertTrue(np.isfinite(values).all() and np.isfinite(channels).all())

    def test_single_annulus_matches_analytical_error(self):
        p = self.y.copy()
        mask = (self.geo.radius>=6)&(self.geo.radius<8)
        p[:,1,mask] += .1*self.x[:,mask]
        _,channels,_,_ = self.eval.compare(p)
        np.testing.assert_allclose(channels[:,:,3],np.tile([0.,10/25,0.],(3,1)),atol=1e-12)

    def test_known_central_contrasts_common_bias_and_reversal(self):
        core = self.geo.radius<2
        p = self.y.copy()
        p[:,1,core] += .05*self.x[:,core]
        p[:,2,core] -= .10*self.x[:,core]
        scores,_,core_values,_ = self.eval.compare(p)
        np.testing.assert_allclose(core_values,np.tile([10,25,60],(3,1)),atol=1e-12)
        np.testing.assert_allclose(scores[:,4:],np.tile([10,5,15],(3,1)),atol=1e-12)
        common = self.y.copy()
        common[:,:,core] += .03*self.x[:,None,core]
        np.testing.assert_allclose(self.eval.compare(common)[0][:,4:],0.,atol=1e-12)
        reversal = self.y[:,::-1]
        np.testing.assert_allclose(self.eval.compare(reversal)[0][:,4:],40.,atol=1e-12)

    def test_bad_densities_alignment_and_heldout_access_fail(self):
        for value in (0.,-1.,np.nan,np.inf):
            p = self.y.copy()
            p[0,0,0,0] = value
            with self.assertRaises(ValueError):
                self.eval.compare(p)
        for p in (self.y[:2],self.y[:,:,:99]):
            with self.assertRaises(ValueError):
                self.eval.compare(p)
        guarded = DevelopmentMaps(np.zeros((2,4,100,100)),np.asarray([0,-1]))
        with self.assertRaises(ValueError):
            guarded[[0,1],1:]

    def test_triplets_equal_halo_means_and_paired_bootstrap(self):
        halos = np.repeat(['small','large'],3)
        proj = np.tile([0,1,2],2)
        ids,values = reduce_halos([1.,2.,3.,100.,110.,120.],halos,proj)
        self.assertEqual(ids.tolist(),['large','small'])
        np.testing.assert_array_equal(values,[110.,2.])
        self.assertEqual(values.mean(),56.)
        with self.assertRaises(ValueError):
            reduce_halos([1.,2.,3.],['a']*3,[0,0,1])
        boot = Bootstrap(2,self.cfg['bootstrap'])
        values = np.array([-2.,-1.])
        expected = values[boot.indices].mean(axis=1)
        np.testing.assert_allclose(boot.interval(values),[-1.5,*np.percentile(expected,[2.5,97.5])])
        np.testing.assert_allclose(boot.interval(2*values),np.array(boot.interval(values))*2)

    def test_tolerance_boundaries_ci_strictness_and_no_model(self):
        def scores(*x):
            return dict(zip(METRICS,x))
        by = {'matched-unet':scores(1,1,1,1,1),
              'padt-boundary':scores(1.05,1.05,1.05,.8,1),
              'padt-ineligible':scores(1.0,1.0,1.05,.7,1.001),
              'padt-zero-ci':scores(1.,1.,1.,.8,.8),
              'padt-zero-radial':scores(1.,1.,1.,1.,1.)}
        chosen,rows = select(by,eligibility(by),{'padt-boundary':-.001,'padt-ineligible':-.01,'padt-zero-ci':0.,
                                                  'padt-zero-radial':-.1},self.cfg)
        self.assertEqual(chosen['balanced_physics_guided_model'],'padt-boundary')
        self.assertEqual([r['selected'] for r in chosen['sensitivity']],[NO_MODEL,NO_MODEL,'padt-boundary'])
        reasons = {r['model']:r['reasons'] for r in rows if r['tolerance']==.05}
        self.assertIn('central_contrast_worse_than_reference',reasons['padt-ineligible'])
        self.assertIn('radial_ci_upper_not_strictly_negative',reasons['padt-zero-ci'])
        self.assertIn('radial_error_not_strictly_lower',reasons['padt-zero-radial'])

    def test_pareto_and_lexicographic_ties(self):
        rows = {'matched-unet':dict(zip(METRICS,(1,1,1,1,1))),
                'padt-a':dict(zip(METRICS,(.9,.9,.8,.7,.8))),
                'padt-b':dict(zip(METRICS,(.9,.9,.8,.7,.8))),
                'padt-c':dict(zip(METRICS,(.95,.9,.8,.8,.8))),
                'identity':dict(zip(METRICS,(.01,.01,.01,.01,.01)))}
        self.assertTrue(dominates(rows['padt-a'],rows['padt-c']))
        self.assertFalse(dominates(rows['padt-a'],rows['padt-b']))
        result,_ = select(rows,eligibility(rows),dict.fromkeys(rows,-.01),self.cfg)
        self.assertEqual(result['best_reconstruction_model'],'padt-a')
        self.assertEqual(result['balanced_physics_guided_model'],'padt-a')
        self.assertEqual(result['sensitivity'][-1]['frontier'],['padt-a','padt-b'])

    def test_best_reconstruction_breaks_log_tie_on_hf_before_lf(self):
        rows = {'matched-unet':dict(zip(METRICS,(1,1,1,1,1))),
                'padt-a':dict(zip(METRICS,(.9,.5,.9,.7,.8))),
                'padt-b':dict(zip(METRICS,(.9,.8,.6,.7,.8)))}
        result,_ = select(rows,eligibility(rows),dict.fromkeys(rows,-.01),self.cfg)
        self.assertEqual(result['best_reconstruction_model'],'padt-b')
        self.assertEqual(len(ADJACENT),2)


if __name__=='__main__':
    unittest.main()
