from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from dmbench.geometry import Geometry
from dmbench.io import read_json
from dmbench.stage5_cv.metrics import Evaluation
from dmbench.stage6.padt.evaluate import selection
from dmbench.stage6.padt.model import PADTNet, RADIAL
from dmbench.stage6.padt.physics import Objectives, Reconstruction, RingJumps, empirical_prior, normalize_numpy
from dmbench.stage6.padt.protocol import CONFIG, fit_statistics, roles
from dmbench.stage6.padt.train import fit, model_from
from dmbench.stage6.source import FoldSource


class PADTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.geo = Geometry()
        rng = np.random.default_rng(433)
        self.images = np.exp(3.-self.geo.radius/25.+rng.normal(0,.15,(21,100,100)))
        x = self.images
        y = np.stack([x*(1-.08*k*np.exp(-self.geo.radius/10.)) for k in (1,2,3)],1)
        y *= np.linspace(.92,1.08,len(y))[:,None,None,None]
        self.maps = np.concatenate((x[:,None],y),1)
        md = dict(fold=np.repeat([0,0,1,2,3,4,-1],3), row=np.arange(21),
                  projection=np.tile([0,1,2],7), redshift=np.zeros(21), halo=np.repeat(np.arange(7),3))
        self.source = FoldSource(self.maps,md,np.arange(6),y[:6],self.geo,{}, {})
        self.cfg = read_json(CONFIG)
        self.cfg.update(epochs=2,batch_size=4,threads=2)

    def test_training_prior_and_strict_partition(self):
        groups,_ = roles(self.source,self.cfg,False)
        self.assertEqual(len(groups['fit']),9)
        self.assertEqual(len(groups['monitor']),3)
        self.assertEqual(len(groups['calibration']),3)
        self.assertEqual(len(groups['assessment']),3)
        self.assertFalse(set(np.flatnonzero(self.source.meta['fold']<0)) &
                         set(np.concatenate(list(groups.values()))))
        valid = self.maps[groups['fit']]
        profiles = self.geo.profile(valid)
        expected = (profiles[:,1:]/profiles[:,:1]).mean(0)
        # Make every non-fit target unreadable to the numerical statistics.
        self.maps[self.source.meta['fold']<=0,1:] = np.nan
        self.maps[self.source.meta['fold']==4,1:] = np.nan
        got = empirical_prior(self.maps,self.source.meta,groups['fit'],self.geo)
        np.testing.assert_allclose(got,expected,rtol=1e-13)
        stats = fit_statistics(self.source,groups['fit'],self.cfg)
        np.testing.assert_allclose(stats['prior'],expected,rtol=1e-13)
        self.assertTrue(np.isfinite(stats['loss_reference']).all())
        self.assertEqual(len(stats['feature_mean']),104)

    def test_exact_annuli_corners_ring_and_gradients(self):
        x = self.maps[:2,0]
        base = self.maps[:2,1:]
        target = np.broadcast_to(np.linspace(.8,1.15,25),(2,3,25))
        calibrated,factors = normalize_numpy(base,x,target,self.geo)
        np.testing.assert_allclose(self.geo.profile(calibrated),self.geo.profile(x)[:,None]*target,rtol=1e-13)
        np.testing.assert_array_equal(calibrated[...,~self.geo.disk],base[...,~self.geo.disk])
        for annulus in range(25):
            pixels = self.geo.bins == annulus
            measured = calibrated[...,self.geo.disk][...,pixels]/base[...,self.geo.disk][...,pixels]
            np.testing.assert_allclose(measured,np.broadcast_to(factors[...,annulus,None],measured.shape),rtol=1e-13)
        seam, rim = RingJumps(self.geo)(factors)
        self.assertTrue((seam>0).all() and (rim>=0).all())
        layer=Reconstruction()
        xx=torch.tensor(x[:,None],dtype=torch.float32)
        bb=torch.tensor(base,dtype=torch.float32,requires_grad=True)
        rr=torch.tensor(target.copy(),dtype=torch.float32,requires_grad=True)
        got,_=layer.normalize(bb,xx,rr)
        torch.testing.assert_close(layer.profile(got),layer.profile(xx)*rr,rtol=2e-6,atol=1e-6)
        corners = torch.from_numpy(~self.geo.disk).flatten()
        torch.testing.assert_close(got.flatten(-2)[...,corners],bb.flatten(-2)[...,corners],rtol=0,atol=0)
        got.log10().mean().backward()
        self.assertTrue(torch.isfinite(bb.grad).all() and torch.isfinite(rr.grad).all())

    def test_initial_expert_and_spatial_match_p4(self):
        groups,_ = roles(self.source,self.cfg,False)
        stats = fit_statistics(self.source,groups['fit'],self.cfg)
        xx=torch.tensor(self.images[:2,None],dtype=torch.float32)
        baseline,_=normalize_numpy(self.maps[:2,:1].repeat(3,axis=1),self.images[:2],np.asarray(stats['prior']),self.geo)
        for name in (RADIAL,'fixed','reconstruction','radial','tv'):
            model=PADTNet(self.cfg,stats,name)
            ratio=model.expert(xx)
            torch.testing.assert_close(ratio,model.expert.prior.expand_as(ratio),rtol=0,atol=0)
            p,_=model(xx)
            self.assertTrue(torch.isfinite(p).all() and (p>0).all())
            np.testing.assert_allclose(p.detach().numpy(),baseline,rtol=3e-6)
            if name=='tv':
                y=torch.tensor(self.maps[:2,1:],dtype=torch.float32)
                Objectives(model.annular,self.cfg['sigma'])(xx,y,p).sum().backward()
                for params in (model.expert.net[-1],model.unet.head,model.detail[-1]):
                    self.assertTrue(torch.isfinite(params.weight.grad).all())
                    self.assertGreater(float(params.weight.grad.abs().sum()),0.)

    def test_loss_matches_tv_benchmark_and_constant_cdm(self):
        layer=Reconstruction()
        loss=Objectives(layer,2.)
        x,y=self.maps[:3,:1],self.maps[:3,1:]
        p=np.roll(y,1,axis=-1)
        reference=Evaluation(x[:,0],y,self.geo).compare(p)[0]
        args=[torch.tensor(a,dtype=torch.float32) for a in (x,y,p)]
        actual=loss(*args)
        self.assertAlmostEqual(float(actual[0]),float(reference[...,4].mean()),places=6)
        self.assertAlmostEqual(float(actual[2]),float(reference[...,1].mean()),places=4)
        self.assertEqual(float(loss(torch.ones_like(args[0]),*args[1:])[2]),0.)

    def test_checkpoint_resume_and_promotion_guard(self):
        groups,_=roles(self.source,self.cfg,False)
        stats=fit_statistics(self.source,groups['fit'],self.cfg)
        state=dict(device='cpu',config=self.cfg,protocol_id='test',rows={k:v.tolist() for k,v in groups.items()})
        with tempfile.TemporaryDirectory() as tmp:
            resumed=Path(tmp)/'resumed.pt'
            full=Path(tmp)/'full.pt'
            fit(resumed,self.source,groups,state,RADIAL,stats,'test',stop=1)
            a=fit(resumed,self.source,groups,state,RADIAL,stats,'test')
            b=fit(full,self.source,groups,state,RADIAL,stats,'test')
            self.assertEqual([e['epoch'] for e in a['history']],[1,2])
            for key in a['best_weights']:
                torch.testing.assert_close(a['best_weights'][key],b['best_weights'][key],rtol=0,atol=0)
            model=model_from(a,'cpu')
            p,_=model(torch.tensor(self.images[:1,None],dtype=torch.float32))
            self.assertEqual(p.shape,(1,3,100,100))
        data = dict(sigma='all', radial_change_mae_pp=8.,tv_response_error_pp=20., log10_mae=.08,
                    sliced_wasserstein1_px=1.,delta_correlation=.3)
        rows=[dict(model=n,**data) for n in ('unet',*self.cfg['objectives'])]
        rows[1].update(tv_response_error_pp=18.,log10_mae=.09)
        self.assertIsNone(selection(rows,self.cfg)['selected'])
        rows[2].update(tv_response_error_pp=18.)
        self.assertEqual(selection(rows,self.cfg)['selected'],'reconstruction')


if __name__ == '__main__':
    unittest.main()
