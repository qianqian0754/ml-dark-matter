import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dmbench.geometry import Geometry
from dmbench.io import read_json
from dmbench.neural import train
from dmbench.stage4 import (MATRIX, MANDATORY, ROOT, Job, fair_ranking, final_success, job_matrix,
                            promotes, run_job, scoring, structure_choice, verify_cohort)
from dmbench.stage4_plots import (components_figure, density_detail, find_crops, magnified,
                                 map_atlas, peak_overlay, quantitative, scale_recovery)
from dmbench.stage4_preflight import score_archive, verify_previous_results
from dmbench.stage4_report import build_pdf, collected, contrasts, example_selection, full_decision
from dmbench.structure_metrics import StructureEvaluator


class Stage4Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(5)
        self.maps = np.exp(rng.normal(scale=.25,size=(36,4,24,24)))
        self.meta = dict(row=np.arange(36),halo=np.repeat([f'h{i}' for i in range(12)],3),
                         fold=np.array([0]*12+[1]*21+[-1]*3),projection=np.tile(np.arange(3),12),
                         redshift=np.zeros(36))
        self.tx_config = read_json(ROOT/'configs/all_redshifts_rot4_logratio.json')
        self.tx_config.update(device='cpu',precision='float32',gpu_cache=False,max_epochs=80,threads=2,
                              schedule_epochs=80,validation_every=1,early_stopping=False,profile=True,
                              stage4_shape=[24,24],stage4_variant='F2c',max_batches_per_epoch=1)
        self.geometry = Geometry((24,24))

    def test_mandatory_screening_matrix_and_historical_numbers(self):
        self.assertEqual(job_matrix('/absent','screen-b0')+job_matrix('/absent','screen'),
                         [Job(name,0,433,30) for name in MANDATORY])
        self.assertEqual(tuple(read_json(MATRIX)['variants']),MANDATORY)
        if (ROOT/'results/benchmark_v1/stage_01_baselines/summary.csv').is_file():
            self.assertEqual(len(verify_previous_results(ROOT/'results/benchmark_v1',ROOT/'results/stage3_v1')),8)

    def test_holdout_guard_precedes_all_map_reads(self):
        class Unreadable:
            def __getitem__(self,key):
                raise AssertionError('Read map values before validating partition')
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaisesRegex(ValueError,'only development'):
                train(Unreadable(),self.meta,np.array([1,35]),np.arange(2,3),self.geometry,
                      self.tx_config,'unet','log_ratio',433,Path(name)/'no',stop_epoch=1)
            with self.assertRaisesRegex(ValueError,'prescribed development'):
                run_job(name,{'config':self.tx_config},Unreadable(),self.meta,Job('B0',0,433,1,True),
                        training_indices=(np.array([35]),np.arange(2)))
            cache = Path(name)
            (cache/'cohort.npz').write_bytes(b'wrong cache')
            with self.assertRaisesRegex(ValueError,'exact original fold'):
                verify_cohort(cache,'fixed checksum')
        with self.assertRaisesRegex(ValueError,'development forecasts'):
            example_selection([{'fold':-1}])

    def test_exact_resume_on_the_eighty_epoch_schedule(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            args = (self.maps,self.meta,np.arange(12,33),np.arange(12),
                    self.geometry,self.tx_config,'unet','log_ratio',433)
            train(*args,root/'uninterrupted',stop_epoch=3,resumable=True)
            train(*args,root/'resumed',stop_epoch=1,resumable=True)
            train(*args,root/'resumed',stop_epoch=3,resumable=True)
            a,b = (torch.load(root/k/'latest.pt',weights_only=True)
                   for k in ('uninterrupted','resumed'))
            self.assertEqual(a['scheduler'],b['scheduler'])
            self.assertEqual(a['scheduler']['T_max'],80)
            self.assertEqual(a['python_rng'],b['python_rng'])
            self.assertEqual(a['numpy_rng'],b['numpy_rng'])
            for k in a['weights']:
                torch.testing.assert_close(a['weights'][k],b['weights'][k],rtol=0,atol=0)
            for key in ('generator','rng'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            for ref,test in zip(a['progress'][-1],b['progress'][-1]):
                self.assertEqual(ref['training_objective'],test['training_objective'])
                self.assertEqual(ref['validation_score'],test['validation_score'])
            self.assertEqual(read_json(root/'resumed/run.json')['trained_epochs'],3)

    def test_score_guardrails_and_ties(self):
        b0 = dict(peak_f1=.2,hf_corr=.2,hf_mae=.1,structure_skill=.1,
                  log10_mae=.08,radial_change_mae_pp=6,core_relative_mae_pp=10)
        new = dict(b0,peak_f1=.24,hf_corr=.22,hf_mae=.094,structure_skill=.11)
        self.assertTrue(promotes(new,b0))
        self.assertFalse(promotes(dict(new,core_relative_mae_pp=11.01),b0))
        self.assertAlmostEqual(scoring(new,b0),.033)
        history = [dict(epoch=i,structure_metrics=new) for i in (10,5)]
        self.assertEqual(structure_choice(history,b0)['epoch'],5)
        self.assertEqual(fair_ranking([('F1a',.3),('F1b',.2),('F3a',.1)])[1][0],'F3a')
        self.assertTrue(final_success(new,b0,{i:new for i in range(5)},{i:b0 for i in range(5)})['success'])

    def test_deterministic_example_selection(self):
        rows = [dict(fold=i%5,row=i,sigma=s,log10_mae=.01*(i//3)) for i in range(11) for s in (.1,.3,1.)]
        chosen = example_selection(rows)
        self.assertEqual(len(chosen),9)
        self.assertEqual(chosen,example_selection(list(reversed(rows))))
        self.assertEqual([r['row'] for r in chosen[:3]],[1,5,9])

    def test_appendix_figures_preserve_decimal_cross_sections(self):
        x = np.ones((24,24))
        y = x.copy()
        y[5,5] = 5
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            for sigma in (.1,.3):
                case = dict(row=2,fold=0,sigma=sigma,quantile='median')
                map_atlas(path/f'2_{sigma:g}_median',x,y,{},case)
            self.assertEqual({p.name for p in path.glob('*.pdf')},
                             {'2_0.1_median.pdf','2_0.3_median.pdf'})

    def test_scoring_aggregation_figures_and_report(self):
        x = np.ones((3,24,24))
        x[:,5,6] = 4
        y = np.broadcast_to(x[:,None],(3,3,24,24)).copy()
        y[:,:,6,6] = 10
        y[:,:,18,18] = 5
        # A distinct NDArray simulates a forecast on the exact same row IDs.
        outputs = {'Reference U-Net': .8*y+.2, 'B0': .75*y+.25, 'F5b': y.copy()}
        meta = dict(halo=np.array(['a','b','c']),row=np.arange(3),redshift=np.zeros(3),projection=np.arange(3))
        helper = StructureEvaluator(x,y,self.geometry,full=True)
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            figs = dest/'figures'
            groups = {}
            policies = ('standard','log','structure')
            for (model,p),policy in zip(outputs.items(),policies):
                groups[model,policy] = []
                for fold in range(5):
                    rel = dest/model/f'fold{fold}'
                    md = dict(meta,halo=np.array([f'{h}{fold}' for h in meta['halo']]))
                    score_archive(helper,p,md,model,fold,rel,policy)
                    groups[model,policy].append(rel/'per_map.csv')
            summary, folds, sensitivity, halos, spectra = collected(groups)
            intervals = list(contrasts(halos,[('B0','log')]))
            self.assertEqual(len(sensitivity),3*4*3*5)
            self.assertTrue(any(r['scope']=='folds_1_to_4' for r in summary))
            gate = dict(measured=dict(gain_over_zero=.2,gain_over_chance=.02,matched_nonzero_fraction=.9))
            decision = full_decision(['F5b'],summary,folds,gate)
            main = [r for r in summary if r['scope']=='all']
            view = dict(quantile='median',fold=0,row=0,sigma=.1)
            p = {m:v[0,0] for m,v in outputs.items()}
            map_atlas(figs/'01_density_atlas',x[0],y[0,0],p,view)
            magnified(figs/'02_magnified',find_crops([(view,x[0],y[0,0],p)]),'F5b')
            density_detail(figs/'03_high_frequency',x[0],y[0,0],p,view)
            overlay = peak_overlay(figs/'04_peak_overlay',x[0],y[0,0],p['F5b'],'F5b',view)
            quantitative(figs/'05_quantitative',main,intervals)
            scale_recovery(figs/'06_scales',main,spectra)
            components_figure(figs/'07_components',[dict(label='F5b',fields=[('Gate',x[0]),('detail',y[0,0])])])
            corr = [dict(scope='all',sigma='all',cdm_peaks=1,sidm_peaks=2,correspondence=.5,
                         chance_correspondence=.2,median_matched_displacement_px=1)]
            screening = [dict(model='B0',policy='log',epoch=30,qualifies=False,score=0,**{
                         k:main[0][k] for k in ('peak_f1','hf_mae','structure_skill')})]
            build_pdf(dest,screening,summary,[],corr,[],decision,overlay,synthetic=True)
            self.assertTrue((dest/'stage4_report.pdf').read_bytes().startswith(b'%PDF'))
            self.assertEqual(len(list(figs.glob('*.png'))),7)
            self.assertEqual(len(list(figs.glob('*.pdf'))),7)
