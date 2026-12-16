"""Direct numerical comparisons with the reviewed scientific implementation."""
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from darkmatter_final import PROJECT
from darkmatter_final.artifacts.historical_replay import Development, Inputs
from darkmatter_final.artifacts.provenance import csv_records, verify_output
from darkmatter_final.config import NEURAL_CONFIG
from darkmatter_final.data.dataset import Dataset
from darkmatter_final.evaluation.aggregation import reduce_halos
from darkmatter_final.evaluation.metrics import Evaluation
from darkmatter_final.evaluation.statistics import Bootstrap
from darkmatter_final.models import MODELS, model_for
from darkmatter_final.models.padt import Reconstruction
from darkmatter_final.models.random_forest import pixel_features
from darkmatter_final.models.simple_function import fit_simple
from darkmatter_final.run import parser
from darkmatter_final.training.inference import analytical_predict, neural_predict, random_forest_predict
from darkmatter_final.training.losses import Objectives, empirical_prior, fit_statistics
from darkmatter_final.data.preprocessing import Transform

from dmbench.classical import classical_predict, fit_simple as original_simple, pixel_features as original_features
from dmbench.classical import forest_predict
from dmbench.final_benchmark.metrics import Evaluation as OriginalEvaluation, Bootstrap as OriginalBootstrap
from dmbench.final_benchmark.metrics import reduce_halos as original_reduce
from dmbench.neural import project_positive
from dmbench.stage6.final_cv.protocol import manifest
from dmbench.stage6.final_cv.workflow import checkpoint
from dmbench.stage6.padt.physics import Objectives as OriginalObjectives, Reconstruction as OriginalReconstruction
from dmbench.stage6.padt.protocol import fit_statistics as original_fit_statistics
from dmbench.stage6.padt_v2.train import forecast as original_forecast, model_for as original_model


class ReviewedEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args=parser().parse_args(['benchmark','--out','unused'])
        cls.reference=Development(Inputs.locate(args))
        cls.audit=cls.reference.audit
        cls.path=Path(os.environ.get('DM_PREPARED_TEST_CACHE',PROJECT/'results/prepared'))
        cls.prepared=Dataset(cls.path)
        torch.set_num_threads(4)

    def test_data_membership_protocol_and_native_precision(self):
        for field,values in self.audit.meta.items():
            np.testing.assert_array_equal(self.prepared.meta[field],values)
        for fold,groups in enumerate(self.audit.groups):
            for role,idx in self.prepared.roles('padt-radial',fold).items():
                np.testing.assert_array_equal(idx,groups[role])
            rows=groups['outer'][:6]
            np.testing.assert_array_equal(self.prepared.maps[rows],self.audit.source.maps[rows])
        config,nominal,factors,effective=manifest()
        self.assertEqual(NEURAL_CONFIG,dict(config=config,nominal=nominal,global_factors=factors,effective=effective))

    def test_simple_fit_baselines_and_forest_features(self):
        fold=0
        idx=self.audit.groups[fold]['fit'][:24]
        meta=self.audit.meta
        src=self.audit.source
        selected_halos=np.unique(meta['halo'][idx])[:5]
        idx=self.audit.groups[fold]['fit'][np.isin(meta['halo'][self.audit.groups[fold]['fit']],selected_halos)]
        self.assertEqual(fit_simple(src.maps,meta,idx,src.geometry),original_simple(src.maps,meta,idx,src.geometry))
        outer=self.audit.groups[fold]['outer']
        x=src.maps[outer,0]
        simple,entry=self.reference.simple(fold,x)
        replay=analytical_predict(entry['parameters'],x,src.geometry,1e-6)
        rel=float(np.max(np.abs(replay/simple-1)))
        print(f'Simple Function fold 0 max relative density difference to saved forecast: {rel:.3g}',flush=True)
        np.testing.assert_allclose(replay,simple,rtol=2e-13,atol=0)
        np.testing.assert_array_equal(analytical_predict({'family':'identity'},x[:3],src.geometry,1e-6),
                                      classical_predict({'family':'identity'},x[:3],src.geometry))
        scale=Transform.fit(src.maps,idx)
        np.testing.assert_array_equal(pixel_features(x[0],scale,src.geometry),
                                      original_features(x[0],scale,src.geometry))

        class PixelPredictor:
            def predict(self,features):
                return np.stack((.02*features[:,0],.01*features[:,1],.005*features[:,2]),axis=1)

        forest=PixelPredictor()
        old=project_positive(x[:3],forest_predict(forest,x[:3],scale,'log_ratio',src.geometry),1e-6)[0]
        np.testing.assert_array_equal(random_forest_predict(forest,scale,x[:3],src.geometry,1e-6),old)

    def test_neural_checkpoints_preprocessing_features_and_losses(self):
        for fold in (0,4):
            root,state,groups,(stats,_,_)=self.reference.training_state(fold)
            source=self.audit.source
            old=original_fit_statistics(source,groups['fit'],state['config'])
            new=fit_statistics(self.prepared,groups['fit'],state['config'])
            self.assertEqual(new,old)
            differences={key:float(np.max(np.abs(np.asarray(new[key])-np.asarray(stats[key])))) for key in new}
            print(f'Fold {fold} fresh vs archived fit-stat maximum absolute differences {differences}',flush=True)
            np.testing.assert_allclose(new['prior'],stats['prior'],rtol=2e-13,atol=0)
            for name in ('feature_mean','feature_std','loss_reference'):
                np.testing.assert_allclose(new[name],stats[name],rtol=3e-5,atol=3e-7)
            rows=groups['outer'][:3]
            maps=source.maps[rows]
            cdm=maps[:,0]
            x=torch.from_numpy(cdm[:,None].astype(np.float32))
            modern=Reconstruction()
            original=OriginalReconstruction()
            torch.testing.assert_close(modern.features(x),original.features(x),rtol=0,atol=0)
            np.testing.assert_array_equal(new['prior'],empirical_prior(
                self.prepared.maps,self.prepared.meta,groups['fit'],self.prepared.geometry))
            targets=torch.from_numpy(maps[:,1:].astype(np.float32))
            for name,nparams in (('matched-unet',118163),('padt-radial',145617)):
                weights,entry=checkpoint(root,state,name,'final')
                self.assertEqual(entry['epoch'],30)
                model=original_model(name,state['config'],stats,'cpu')
                model.load_state_dict(weights,strict=True)
                out=original_forecast(model,cdm,'cpu',state['config']['batch_size'])[0]
                current=neural_predict(name,state['config'],stats,weights,cdm,'cpu')
                np.testing.assert_array_equal(current,out)
                self.assertEqual(sum(p.numel() for p in model_for(name,state['config'],stats,'cpu').parameters()),nparams)
                p=torch.from_numpy(current)
                torch.testing.assert_close(Objectives(modern,2.)(x,targets,p),
                                           OriginalObjectives(original,2.)(x,targets,p),rtol=0,atol=0)

    def test_metric_aggregation_and_bootstrap_equivalence(self):
        idx=self.audit.groups[0]['outer'][:18]
        x,y=self.audit.source.maps[idx,0],self.audit.source.maps[idx,1:]
        p=np.maximum(x[:,None]*(1+np.array([.005,.01,-.07])[None,:,None,None]),1e-6*x[:,None])
        geometry=self.prepared.geometry
        gaussian=self.reference.spec['gaussian']
        expected=OriginalEvaluation(x,y,self.audit.source.geometry,gaussian).compare(p)
        actual=Evaluation(x,y,geometry,gaussian).compare(p)
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a,b)
        meta=self.audit.meta
        # The selected rows can span incomplete triplets in source order. Restrict to six complete halos.
        fold=self.audit.groups[0]['outer']
        names=np.unique(meta['halo'][fold])[:6]
        idx=fold[np.isin(meta['halo'][fold],names)]
        scores=np.arange(len(idx)*5,dtype=float).reshape(len(idx),5)
        modern=reduce_halos(scores,meta['halo'][idx],meta['projection'][idx])
        orig=original_reduce(scores,meta['halo'][idx],meta['projection'][idx])
        for a,b in zip(modern,orig):
            np.testing.assert_array_equal(a,b)
        config=self.reference.spec['bootstrap']
        for a,b in zip(Bootstrap(6,config).interval(modern[1]),OriginalBootstrap(6,config).interval(orig[1])):
            np.testing.assert_array_equal(a,b)

    def test_completed_five_model_scores(self):
        final=Path(os.environ.get('DM_ARCHIVED_TEST_RESULTS',PROJECT/'results/submission/benchmark'))
        verify_output(final)
        old=self.reference.inputs.reference
        for name in ('overall_benchmark','per_projection','per_halo','per_fold','per_redshift','per_cross_section'):
            frozen=csv_records(old/f'{name}.csv')
            assembled=csv_records(final/f'{name}.csv')
            self.assertEqual({r['model'] for r in assembled},set(MODELS))
            for model in set(MODELS)-{'simple_function'}:
                original=[r for r in frozen if r['model']==model]
                now=[r for r in assembled if r['model']==model]
                self.assertEqual(now,[{k:r[k] for k in now[0]} for r in original])
            initial=csv_records(PROJECT/'results/benchmark'/f'{name}.csv')
            self.assertEqual([r for r in assembled if r['model']=='simple_function'],
                             [r for r in initial if r['model']=='simple_function'])
