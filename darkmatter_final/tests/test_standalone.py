"""End-to-end smoke and unit checks using only reproducible synthetic densities."""
import csv
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from darkmatter_final import PROJECT
from darkmatter_final.data.dataset import Dataset, DevelopmentMaps, prepare_data
from darkmatter_final.data.geometry import Geometry
from darkmatter_final.data.splits import assign_groups
from darkmatter_final.evaluation.aggregation import reduce_halos
from darkmatter_final.evaluation.metrics import Evaluation, frequency
from darkmatter_final.evaluation.statistics import Bootstrap
from darkmatter_final.io import CHANNELS, read_json
from darkmatter_final.models import model_for
from darkmatter_final.models.padt import Reconstruction
from darkmatter_final.models.random_forest import pixel_features
from darkmatter_final.data.preprocessing import Transform
from darkmatter_final.training.workflow import configuration, inspect_models, open_fit
from darkmatter_final.training.losses import Objectives, fit_statistics


def fixture(folder):
    """Small float64 NCHW data in the same protocol-4 NumPy layout."""
    raw, split = folder/'fixture.pkl', folder/'split.npz'
    groups=15
    n=groups*3
    row=np.arange(n)
    redshift=np.repeat(np.resize([0.,.125,.25,.375],groups),3)
    match_id=np.repeat([f'halo{i:02d}' for i in range(groups)],3)
    halo=np.array([f'z={float(z)!r}|{h}' for z,h in zip(redshift,match_id)])
    mass=np.repeat(np.linspace(1.,3.,groups),3)
    projection=np.tile([0,1,2],groups)
    fold=assign_groups(halo,mass)
    yy,xx=np.indices((100,100))
    radius=Geometry().radius
    cdm=1.3+(np.arange(n)[:,None,None]%8)*.03+.2*np.exp(-radius/12)
    cdm=cdm+.05*np.sin(xx/3+np.arange(n)[:,None,None])+.035*np.cos(yy/8)
    corrections=np.stack([s*.1*np.log((radius+1.7)*.32)/(radius+1.7)+s*.025*np.cos(xx/4+yy/9)
                          for s in (.1,.3,1.)])
    maps=np.concatenate((cdm[:,None],cdm[:,None]+corrections),axis=1)
    # A sentinel checks that real held-out values cannot affect preparation.
    maps[fold<0,1:]=np.nan
    metadata=dict(channels=CHANNELS,mask=np.ones((n,4),dtype=bool),redshift=redshift,match_id=match_id,
                  projection=projection,log10_M200_cdm=mass)
    raw.write_bytes(pickle.dumps((metadata,maps),protocol=4))
    np.savez(split,row=row,redshift=redshift,match_id=match_id,halo=halo,mass=mass,projection=projection,fold=fold)
    return raw,split


class ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        folder=Path(cls.temp.name)
        raw,split=fixture(folder)
        cls.cache=folder/'cache'
        prepare_data(raw,split,cls.cache,smoke=True)
        cls.source=Dataset(cls.cache)

    def test_membership_and_heldout_rejection(self):
        meta=self.source.meta
        np.testing.assert_array_equal(meta['fold'],assign_groups(meta['halo'],meta['mass']))
        for fold in range(5):
            roles=self.source.roles('padt-radial',fold)
            self.assertTrue(np.all(meta['fold'][roles['monitor']]==(fold-1)%5))
            self.assertEqual(len(np.intersect1d(roles['fit'],roles['outer'])),0)
            self.assertEqual(len(np.intersect1d(meta['halo'][roles['fit']],meta['halo'][roles['outer']])),0)

        class NoTouch:
            def __getitem__(self,key):
                raise AssertionError('Backing density data was accessed')

        locked=DevelopmentMaps(NoTouch(),meta['fold'])
        for rows in (np.flatnonzero(meta['fold']<0),-1,slice(None)):
            with self.assertRaisesRegex(ValueError,'development'):
                locked[rows,1:]
        holds=np.flatnonzero(meta['fold']<0)
        stored=np.load(self.cache/'maps.npy',mmap_mode='r',allow_pickle=False)
        self.assertFalse(stored[holds].any())

    def test_features_and_annular_constraints(self):
        roles=self.source.roles('padt-radial',0)
        stats=fit_statistics(self.source,roles['fit'],configuration('padt-radial',True))
        cdm=self.source.maps[roles['outer'][:2],0]
        tensor=torch.from_numpy(cdm[:,None].astype(np.float32))
        annular=Reconstruction()
        features=annular.features(tensor)
        self.assertEqual(tuple(features.shape),(2,104))
        forest=Transform.fit(self.source.maps,roles['fit'])
        self.assertEqual(pixel_features(cdm[0],forest,self.source.geometry).shape,(10000,8))
        counts=inspect_models()
        self.assertEqual(counts['models']['matched-unet']['parameters'],118163)
        self.assertEqual(counts['models']['padt-radial']['parameters'],145617)
        self.assertEqual(counts['radial_expert_parameters'],26571)
        model=model_for('padt-radial',configuration('padt-radial',True),stats,'cpu')
        expected=annular.profile(tensor)*model.expert(tensor)
        y,_=model(tensor)
        self.assertEqual(tuple(y.shape),(2,3,100,100))
        self.assertTrue(torch.all(y>0))
        # Reprojecting a float32 map accumulates another annular sum. Check the
        # algebraic constraint in float64 and compare the float32 path to the
        # original implementation in the archived equivalence test.
        max_error=float((annular.profile(y)-expected).abs().max().detach())
        print(f'Float32 forward annulus reprojection max absolute difference: {max_error:.3g}',flush=True)
        exact=Reconstruction().double()
        base=tensor.double().expand(-1,3,-1,-1)
        ratio=model.expert(tensor).double()
        normalized,_=exact.normalize(base,tensor.double(),ratio)
        torch.testing.assert_close(exact.profile(normalized),exact.profile(tensor.double())*ratio,
                                   rtol=2e-13,atol=1e-14)
        torch.testing.assert_close(normalized[...,exact.index==exact.bins],base[...,exact.index==exact.bins],
                                   rtol=0,atol=0)
        target=torch.from_numpy(self.source.maps[roles['outer'][:2],1:].astype(np.float32))
        losses=Objectives(annular,2.)(tensor,target,y)
        torch.testing.assert_close(losses[0],(y.log10()-target.log10()).abs().mean(),rtol=0,atol=0)
        self.assertTrue(torch.isfinite(losses).all())

    def test_metric_definitions_and_halo_aggregation(self):
        shape=(3,100,100)
        x=np.ones(shape)
        truth=np.ones((3,3,100,100))
        prediction=truth*np.array([1.,2.,4.])[None,:,None,None]
        evaluation=Evaluation(x,truth,Geometry(),configuration_metrics())
        overall,channels,_,_=evaluation.compare(prediction)
        np.testing.assert_allclose(overall[:,0],np.log10(2),rtol=1e-13)
        np.testing.assert_allclose(overall[:,3],100*4/3)
        np.testing.assert_allclose(overall[:,4],150)
        self.assertLess(abs(channels[...,2]).max(),1e-7)
        low,high=frequency(np.log10(prediction),configuration_metrics())
        np.testing.assert_array_equal(low+high,np.log10(prediction).astype('float32'))
        names,pooled=reduce_halos(np.array([1.,5.,2.,7.,10.,4.]),['a']*3+['b']*3,[2,1,0,0,2,1])
        self.assertEqual(names.tolist(),['a','b'])
        np.testing.assert_array_equal(pooled,[8/3,7.])
        samples=Bootstrap(2,dict(seed=2026,resamples=1000,percentiles=[2.5,97.5]))
        np.testing.assert_array_equal(samples.interval(pooled),[29/6,8/3,7.])


def configuration_metrics():
    return dict(sigma_pixels=2,radius_pixels=8,boundary='reflect',dtype='float32')


class IsolatedCLITests(unittest.TestCase):
    def test_isolated_smoke_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            clean=root/'darkmatter_final'
            shutil.copytree(PROJECT,clean,ignore=shutil.ignore_patterns('results','paper_results','__pycache__'))
            self.assertFalse((root/'unified_darkmatter_all_redshifts').exists())
            raw,manifest=fixture(root)
            cache=root/'prepared'
            work=root/'smoke'
            environment=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
            def cli(*args):
                p=subprocess.run([sys.executable,'-B',str(clean/'run.py'),*map(str,args)],cwd=root,
                                 env=environment,text=True,capture_output=True,timeout=250)
                self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            cli('--help')
            cli('inspect')
            cli('prepare-data','--data',raw,'--split-manifest',manifest,'--smoke','--out',cache)
            cli('verify-data','--cache',cache)
            cli('cross-validate','--cache',cache,'--out',work,'--device','cpu','--fold',0)
            cli('cross-validate','--cache',cache,'--out',work,'--device','cpu','--fold',0)
            cli('evaluate','--cache',cache,'--predictions',work/'predictions','--fold',0,'--out',root/'eval')
            with (root/'eval/overall_benchmark.csv').open(encoding='utf-8-sig') as file:
                self.assertEqual(len(list(csv.DictReader(file))),5)
            marker=read_json(root/'eval/completion.json')['identity']
            self.assertTrue(marker['smoke'])
            self.assertFalse(marker['complete_benchmark'])
            self.assertTrue((work/'references/fold0/radial-expert/history.json').is_file())
            source=Dataset(cache)
            padt=work/'fits/padt-radial/fold0'
            _,selected,path=open_fit(source,'padt-radial',0,padt)
            self.assertEqual(selected['epoch'],1)
            self.assertEqual(torch.load(path,weights_only=True)['identity']['model'],'padt-radial')
            with self.assertRaisesRegex(ValueError,'fold'):
                open_fit(source,'padt-radial',1,padt)
            with self.assertRaisesRegex(ValueError,'model'):
                open_fit(source,'matched-unet',0,padt)
            path.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                open_fit(source,'padt-radial',0,padt)
