"""Scientific invariants, leakage barriers and model deployment checks."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from dmbench.data import assign_groups,check_split,d4_numpy
from dmbench.geometry import Geometry
from dmbench.metrics import score_map,mean_score
from dmbench.models import make_model,paired_d4
from dmbench.transforms import Transform,TARGETS
from dmbench.neural import project_positive,decode_tensor,load
from dmbench.classical import pixel_features,fit_simple,classical_predict
from dmbench.pipeline import matrix,select
from dmbench.io import read_json,write_json

ROOT=Path(__file__).resolve().parents[1]

class ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config=read_json(ROOT/'configs'/'formal.json')
        cls.geo=Geometry()
        rng=np.random.default_rng(7)
        cls.x=10**rng.uniform(12,15,(6,100,100))
        cls.y=cls.x[:,None]*rng.uniform(.7,1.3,(6,3,100,100))
        cls.maps=np.concatenate((cls.x[:,None],cls.y),axis=1)

    def test_group_split_and_mass_balance(self):
        h=np.repeat(np.array([f'h{i}' for i in range(265)]),3)
        mass=np.repeat(np.linspace(13,16,265),3)
        folds=assign_groups(h,mass)
        check_split(h,folds)
        self.assertEqual(len(set(h[folds<0])),53)
        np.testing.assert_array_equal(folds,assign_groups(h,mass))
        broken=folds.copy(); broken[0]=(broken[1]+1)%5
        with self.assertRaises(ValueError): check_split(h,broken)

    def test_all_target_roundtrips_and_train_only_statistics(self):
        t=Transform.fit(self.maps,[0,1,2])
        changed=self.maps.copy(); changed[3:]*=1e6
        self.assertEqual(t.to_dict(),Transform.fit(changed,[0,1,2]).to_dict())
        for kind in TARGETS:
            q=t.target(self.x,self.y,kind)
            np.testing.assert_allclose(t.decode(self.x,q,kind),self.y,rtol=3e-6)
            decoded=decode_tensor(torch.from_numpy(self.x[:,None]),torch.from_numpy(q),t,kind).numpy()
            np.testing.assert_allclose(decoded,self.y,rtol=3e-6)

    def test_pair_augmentation_alignment_and_geometry(self):
        x=torch.arange(10000,dtype=torch.float32).reshape(1,1,100,100)
        y=2*x
        for code in range(8):
            a,b=paired_d4(x,y,[code])
            torch.testing.assert_close(b,2*a)
            np.testing.assert_array_equal(a.numpy()[0,0],d4_numpy(x.numpy()[0,0],code))
            np.testing.assert_allclose(self.geo.profile(d4_numpy(self.geo.radius,code)),self.geo.profile(self.geo.radius))

    def test_identity_head_and_odd_grid_shape(self):
        for family in ('unet','cnn'):
            model=make_model(family,self.config)
            out=model(torch.randn(2,2,100,100))
            self.assertEqual(tuple(out.shape),(2,3,100,100))
            self.assertEqual(float(out.detach().abs().max()),0.)
            self.assertEqual(tuple(model(torch.randn(1,2,101,99)).shape),(1,3,101,99))

    def test_annular_cancellation_does_not_hide_pixel_error(self):
        x=np.ones((100,100))*100
        y=x.copy(); pred=x.copy(); pred[:,:50]+=10; pred[:,50:]-=10
        s=score_map(x,y,pred,self.geo)
        self.assertAlmostEqual(s['radial_raw_mae'],0.)
        self.assertAlmostEqual(s['pixel_mape_pct'],10.)
        self.assertGreater(s['sector_pixel_error_pct'],0.)
        self.assertIsNone(s['delta_correlation'])

    def test_equal_halo_weights(self):
        records=[dict(halo='a',e=0.)]*3+[dict(halo='b',e=10.)]
        self.assertEqual(mean_score(records,'e'),5.)

    def test_positivity_is_visible_and_identity_unchanged(self):
        p=np.repeat(self.x[:,None],3,1); p[0,0,0,0]=-1
        q,changed=project_positive(self.x,p,1e-6)
        self.assertEqual(int(changed.sum()),1)
        self.assertEqual(q[0,0,0,0],self.x[0,0,0]*1e-6)
        np.testing.assert_array_equal(q[1:],p[1:])

    def test_rf_features_have_no_target_input(self):
        t=Transform.fit(self.maps,[0,1,2])
        a=pixel_features(self.x[0],t,self.geo)
        b=pixel_features(self.x[0].copy(),t,self.geo)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.shape,(10000,8))
        self.assertTrue(np.isfinite(a).all())

    def test_simple_function_fits_signed_delta_and_is_real_in_corners(self):
        r=self.geo.radius; delta=3e12*np.log(.2*(r+2))/(r+2)
        maps=np.repeat(self.maps[:3].copy(),2,axis=0)
        maps[:,1:]=maps[:,:1]+delta
        meta={'halo':np.array(['a']*3+['b']*3)}
        spec=fit_simple(maps,meta,np.arange(6),self.geo)
        p=classical_predict(spec,maps[:,0],self.geo)
        np.testing.assert_allclose(p-maps[:,:1],np.broadcast_to(delta,p.shape),atol=2e5,rtol=1e-5)
        self.assertTrue(np.isfinite(p).all())

    def test_matrix_and_selection_barrier(self):
        jobs=matrix(self.config)
        self.assertEqual(len(jobs),230)
        self.assertEqual(sum(j['family'] in ('unet','cnn') for j in jobs),180)
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp)/'protocol.json',dict(config=self.config,jobs=jobs,protocol_id='test'))
            with self.assertRaisesRegex(ValueError,'Missing IDs'): select(tmp)

    def test_checkpoint_reload_has_same_prediction(self):
        model=make_model('unet',self.config); model.head.bias.data.fill_(.02)
        t=Transform.fit(self.maps,[0,1,2]); inp=torch.from_numpy(t.input(self.x[:1],self.geo.radius))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt'
            torch.save(dict(weights=model.state_dict(),transform=t.to_dict(),family='unet',kind='relative',config=self.config),path)
            restored,_,_=load(path)
            torch.testing.assert_close(model(inp),restored(inp))

if __name__=='__main__': unittest.main()
