import unittest

import numpy as np
import torch

from dmbench.architectures import Gaussian
from dmbench.structure_losses import (ALPHAS, StructureObjective, gradient_magnitude, norm_factor,
                                     structure_mask, weighted_l1)
from dmbench.structure_metrics import high_pass
from dmbench.stage4_preflight import detail_controls, roundtrip
from dmbench.transforms import Transform


class StructureLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact_reconstruction_and_beta_zero(self):
        rng = np.random.default_rng(4)
        maps = np.exp(rng.normal(size=(3,4,24,24)))
        tx = Transform.fit(maps,np.arange(3))
        result = roundtrip(maps[:,0],maps[:,1:],tx)
        self.assertLess(result['max_roundtrip_log_error_dex'],1e-6)
        controls = dict(detail_controls(maps[:,0],maps[:,1:]))
        self.assertEqual(len(controls),5)
        np.testing.assert_array_equal(next(iter(controls.values())),maps[:,1:])
        full = next(reversed(controls.values()))
        np.testing.assert_allclose(np.log10(full), np.log10(maps[:,1:])-high_pass(np.log10(maps[:,1:]))+
                                   high_pass(np.log10(maps[:,0]))[:,None],atol=1e-7)

    def test_gaussian_consistency_constant_and_rotation(self):
        fields = np.random.default_rng(5).normal(size=(2,3,24,24)).astype(np.float32)
        t = torch.from_numpy(fields)
        for sigma in (1,2,4):
            kernel = Gaussian(sigma,(24,24))
            diff = t-kernel(t)
            np.testing.assert_allclose(diff.numpy(),high_pass(fields,sigma),atol=3e-7,rtol=1e-6)
            np.testing.assert_allclose(high_pass(np.ones_like(fields),sigma),0,atol=1e-7)
            torch.testing.assert_close(torch.rot90(diff,1,(-2,-1)), torch.rot90(t,1,(-2,-1))-
                                       kernel(torch.rot90(t,1,(-2,-1))),atol=3e-7,rtol=1e-6)

    def test_forward_gradients_exclude_boundaries(self):
        error = torch.tensor([[[[0.,2.,4.],[3.,5.,7.]]]])
        torch.testing.assert_close(gradient_magnitude(error),torch.full((1,1),2.5))
        torch.testing.assert_close(gradient_magnitude(error+9),torch.full((1,1),2.5))

    def test_weighted_reduction_normalizes_each_map_and_channel(self):
        error = torch.tensor([[[[1.,0.]],[[0.,2.]]],[[[0.,3.]],[[4.,0.]]]])
        weight = torch.tensor([[[[1.,9.]],[[1.,1.]]],[[[3.,1.]],[[1.,2.]]]])
        expected = (.1+1+.75+4/3)/4
        self.assertAlmostEqual(float(weighted_l1(error,weight)),expected,places=6)

    def test_f1_weights_bounds_and_train_only_mask(self):
        x = np.ones((2,24,24))
        x[:,6,6] = 10
        y = np.ones((2,3,24,24))
        y[:,:,7,17] = 10
        mask = structure_mask(x,y)
        self.assertTrue((mask[:,:,6,6]==1).all() and (mask[:,:,7,17]==1).all())
        for alpha in ALPHAS.values():
            weights = 1+alpha*mask
            self.assertEqual((weights.min(),weights.max()),(1,1+alpha))

    def test_fold_statistics_and_f2_scaling(self):
        t = np.random.default_rng(2).normal(size=(3,3,24,24)).astype(np.float32)
        obj = StructureObjective('F2c',(24,24))
        obj.prepare(t,None,None)
        obj.ready('cpu')
        expected = norm_factor(abs(t).mean((0,2,3)),gradient_magnitude(t).mean(0))
        np.testing.assert_allclose(obj.stats['normalization_factors']['gradient'],expected,rtol=1e-6)
        x = torch.from_numpy(t)
        result,pixel,terms = obj.loss(x,torch.zeros_like(x),())
        torch.testing.assert_close(result,pixel+.25*terms['gradient']+.25*terms['high_frequency'])
        self.assertAlmostEqual(float(terms['gradient']),float(pixel),places=6)
        self.assertAlmostEqual(float(terms['high_frequency']),float(pixel),places=6)
        np.testing.assert_array_equal(norm_factor(np.array([.00001,1.]),np.zeros(2)),[.1,10.])

    def test_f3_components_telescope_and_match_filters(self):
        t = np.random.default_rng(2).normal(size=(3,3,24,24)).astype(np.float32)
        obj = StructureObjective('F3b',(24,24))
        packed = obj.prepare(t,None,None)
        obj.ready('cpu')
        target,base = torch.from_numpy(packed).chunk(2,dim=1)
        detail = target-base
        loss,_,terms = obj.loss(base+detail,torch.from_numpy(packed),(base,detail))
        self.assertLess(float(loss),1e-7)
        self.assertEqual(float(terms['background']+terms['detail']),0.)
