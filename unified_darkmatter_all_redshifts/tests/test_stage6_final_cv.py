"""Frozen manifest, scientific metrics, and Final CV publication invariants."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from dmbench.geometry import Geometry
from dmbench.io import digest, read_json, write_json
from dmbench.pipeline import fingerprint
from dmbench.stage5.experiment import receipt
from dmbench.stage6.padt.physics import Objectives
from dmbench.stage6.padt_v2.protocol import CONFIG_V2_1, DevelopmentMaps
from dmbench.stage6.padt_v2.train import model_for
from dmbench.stage6.final_cv import archives, figures, report
from dmbench.stage6.final_cv.__main__ import jobs, pending
from dmbench.stage6.final_cv.diagnostics import batch_manifest, measure
from dmbench.stage6.final_cv.metrics import Benchmark, METRICS, PhysicalResponse, RESPONSES
from dmbench.stage6.final_cv.protocol import (
    ASSIGNMENTS, CONFIG, GROUPS, fold_state, inventory, manifest, normalization, split, statistics,
)


class FinalCVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.geo = Geometry()
        rr,cc = np.indices((100,100))
        cls.native = np.exp(.23*np.sin(2*np.pi*cc/25)+.18*np.cos(2*np.pi*rr/10)+.1*np.cos(2*np.pi*cc/4))
        cls.meta = dict(row=np.arange(33)+250,halo=np.repeat(np.arange(11),3),
                        fold=np.repeat([0,0,1,1,2,2,3,3,4,4,-1],3),projection=np.tile([0,1,2],11))
        rng = np.random.default_rng(433)
        x = np.asarray(cls.native[None]*np.exp(rng.normal(0,.07,(33,100,100))),dtype=np.float32)
        y = np.stack([x*(1-.05*k*np.exp(-cls.geo.radius/10)) for k in (1,2,3)],1)
        maps = np.concatenate((x[:,None],y),1)
        maps[cls.meta['fold']==-1]=np.nan
        cls.source = SimpleNamespace(meta=cls.meta,maps=DevelopmentMaps(maps,cls.meta['fold']),geometry=cls.geo)

    def test_exact_matrix_and_preserved_settings(self):
        cfg,nominal,factors,eff = manifest()
        base = read_json(CONFIG_V2_1)
        self.assertEqual(len(nominal),21)
        self.assertEqual(len(cfg['objectives']),19)
        self.assertEqual(len(jobs('reference-fits',list(nominal))),10)
        self.assertEqual(len(jobs('spatial',list(nominal))),95)
        self.assertEqual(set(nominal)-{n for names in GROUPS.values() for n in names},set())
        self.assertEqual({k:v for k,v in cfg.items() if k!='objectives'},
                         {k:v for k,v in base.items() if k!='objectives'})
        for model,w in base['objectives'].items():
            self.assertEqual(nominal[model],w)
            self.assertEqual(factors[model],1.)
            self.assertEqual(eff[model],w)
        exact = dict(zip(('padt-balance-05','padt-balance-02','padt-balance-01','padt-balance-00',
                          'padt-multi-reconstruction','padt-multi-balanced','padt-multi-physical'),
                         ([6/7,6/35,6/35,0,0],[.6,.3,.3,0,0],[.4,.4,.4,0,0],[0,.6,.6,0,0],
                          [1,.1,.1,.1,.1],[7/15,7/30,7/30,7/30,7/30],[0,.35,.35,.35,.35])))
        for m,w in exact.items():
            np.testing.assert_allclose(eff[m],w,rtol=1e-15)

    def test_five_fold_roles_and_training_only_statistics(self):
        self.assertEqual(ASSIGNMENTS,((4,(1,2,3)),(0,(2,3,4)),(1,(0,3,4)),(2,(0,1,4)),(3,(0,1,2))))
        outer = []
        cfg,nominal,factors,eff = manifest(True)
        partitions = [split(self.meta,f) for f in range(5)]
        plan = dict(protocol_id='base',config=cfg,device='cpu',source_paths=dict(legacy=None),smoke=True,
                    folds=[{k:self.meta['row'][i].tolist() for k,i in g.items()} for g in partitions])
        for f,g in enumerate(partitions):
            self.assertEqual(set(self.meta['fold'][g['fit']]),set(ASSIGNMENTS[f][1]))
            self.assertEqual(set(self.meta['fold'][g['monitor']]),{ASSIGNMENTS[f][0]})
            outer.extend(g['outer'])
        self.assertEqual(sorted(outer),list(range(30)))
        with self.assertRaises(ValueError):
            self.source.maps[np.arange(30,33)]
        with tempfile.TemporaryDirectory() as work:
            state = fold_state(plan,0)
            allowed = set(partitions[0]['fit'])
            access = []
            class FitOnly:
                def __getitem__(inner, rows):
                    self.assertTrue(set(rows)<=allowed)
                    access.extend(rows)
                    return self.source.maps[rows]
            restricted = SimpleNamespace(maps=FitOnly(),meta=self.meta,geometry=self.geo)
            stats,sha,scales = statistics(restricted,Path(work),state,partitions[0]['fit'],True)
            self.assertEqual(set(access),allowed)
            self.assertEqual(scales,normalization(stats['loss_reference'],'cpu'))
            self.assertEqual(batch_manifest(state)['row_ids'],
                             sorted(np.random.default_rng(433).choice(np.sort(state['rows']['fit']),16,False).tolist()))
            self.assertEqual(statistics(restricted,Path(work),state,partitions[0]['fit'],True),(stats,sha,scales))
            with self.assertRaisesRegex(ValueError,'Protocol conflict'):
                normalization([0,1,1,1,1],'cpu')

    def test_new_metrics_under_exact_truth_and_cdm(self):
        x = self.native[None]
        truth = np.stack([x*(1-i*.08*np.exp(-self.geo.radius/10)) for i in (1,2,3)],1)
        bench = Benchmark(x,truth,self.geo)
        scores,signed,_,_,(p,rel) = bench.score(truth)
        np.testing.assert_allclose(scores[..., [0,1,2,4,5,6,7]],0,atol=1e-12)
        np.testing.assert_allclose(scores[...,3],1,atol=1e-12)
        np.testing.assert_allclose(rel,100*(p/bench.base.cdm_profile-1),rtol=0,atol=0)
        test,zero,*_ = bench.score(bench.native_cdm)
        # FFT power can differ at roundoff between a single CDM channel and a batched broadcast.
        np.testing.assert_allclose(zero,0,atol=1e-10)
        self.assertTrue(np.isnan(test[...,3]).all())
        self.assertEqual(len(METRICS),8)

    def test_physical_rescaling_redistribution_frequency_and_degeneracy(self):
        metric = PhysicalResponse(self.geo)
        x = self.native[None,None]
        base = metric.physical(x)
        c,e,s = metric.signed(metric.physical(2*x),base)
        np.testing.assert_allclose(c,-100,atol=1e-12)
        np.testing.assert_allclose(e,0,atol=1e-12)
        np.testing.assert_allclose(s,0,atol=2e-10)
        redis = x.copy()
        redis[...,self.geo.radius<5]*=2.
        _,enclosed,_ = metric.signed(metric.physical(redis),base)
        self.assertTrue((enclosed<0).all())
        col = np.arange(100)[None,:]
        band_maps = [np.broadcast_to(np.exp(np.cos(2*np.pi*f*col)),(100,100)) for f in (.03,.10,.25)]
        powers,_ = metric.power(np.stack(band_maps))
        np.testing.assert_array_equal(powers.argmax(-1),[0,1,2])
        self.assertTrue(np.isnan(metric.signed(base,metric.physical(np.ones_like(x)))[-1]).all())
        broken = list(base)
        broken[2] = base[2].copy()
        broken[2][...,1]=0
        self.assertTrue(np.isnan(metric.signed(base,broken)[-1][...,1]).all())

    def test_halos_require_complete_channels_and_responses_are_paired(self):
        vals = np.arange(18,dtype=float).reshape(6,3)
        vals[1,0]=np.nan
        halos,projs = np.repeat(['a','b'],3),np.tile([0,1,2],2)
        names,reduced = report.strict_halos(vals[::-1],halos[::-1],projs[::-1])
        self.assertEqual(names.tolist(),['a','b'])
        self.assertTrue(np.isnan(reduced[0,0]))
        np.testing.assert_array_equal(reduced[1],vals[3:].mean(0))
        self.assertTrue(np.isnan(reduced[0].mean()))
        with self.assertRaises(ValueError):
            report.strict_halos(vals,halos,projs+1)
        signed = np.repeat(reduced[...,None],len(RESPONSES),axis=-1)
        contrasts = report.response_contrasts({'truth':signed})
        row = contrasts[0]
        self.assertEqual(row['n_paired_halos'],1)
        self.assertEqual(row['contrast_pp'],1)

    def test_zero_log_training_has_finite_gradients_and_zero_log_diagnostics(self):
        cfg,nominal,factors,eff = manifest(True)
        roles = split(self.meta,0)
        state = dict(config=cfg,device='cpu',fold=0,smoke=True,source_paths=dict(legacy=None),
                     protocol_id='zero-log', rows={k:self.meta['row'][i].tolist() for k,i in roles.items()},
                     row_sha256={'fit':'test-fit'})
        with tempfile.TemporaryDirectory() as work:
            stats,_,scales = statistics(self.source,Path(work),state,roles['fit'],True)
        batch = torch.as_tensor(self.source.maps[roles['fit'][:3]],dtype=torch.float32)
        for name in ('padt-balance-00','padt-multi-physical'):
            model = model_for(name,cfg,stats,'cpu')
            x,y = batch[:,:1],batch[:,1:]
            p,_ = model(x)
            obj = Objectives(model.annular,cfg['sigma'])
            raw = obj(x,y,p)
            loss = (raw*raw.new_tensor(scales)*raw.new_tensor(eff[name])).sum()
            loss.backward()
            self.assertTrue(torch.isfinite(p).all() and (p>0).all())
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            metrics,align = measure(model,obj,batch,nominal[name],eff[name],scales,factors[name],{})
            self.assertEqual(len(metrics),20)
            self.assertEqual(len(align),40)
            for row in metrics:
                if row['loss_name']=='log_mae':
                    self.assertEqual(row['weighted_gradient_l2'],0)
            self.assertTrue(all(r['cosine'] is None for r in align if r['left']=='log_mae'))

    def test_forecast_archive_alignment_and_dtype(self):
        idx = split(self.meta,0)['outer']
        data = self.source.maps[idx,1:]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'example.npz'
            archives.write_forecast(path,self.meta,idx,0,'padt-balance-00','final-sha',data)
            got,_,_,cp = archives.read_forecast(path,self.meta,idx,0,'padt-balance-00')
            np.testing.assert_array_equal(got,data)
            self.assertEqual(got.dtype,data.dtype)
            self.assertEqual(cp,'final-sha')
            with self.assertRaises(ValueError):
                archives.read_forecast(path,self.meta,idx[::-1],0,'padt-balance-00')
            with self.assertRaises(ValueError):
                archives.read_forecast(path,self.meta,idx,1,'padt-balance-00')

    def test_pending_resume_verifies_receipts_and_skips_completed_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            root = out/'fold0/reuse'
            root.mkdir(parents=True)
            _,names,_,_ = manifest(True)
            payload = dict(tasks=list(names),source_hashes=inventory(),folds=[dict(fit=[f]) for f in range(5)])
            state = dict(payload,protocol_id=fingerprint(payload))
            write_json(out/'plan.json',state)
            write_json(root/'weights.json',{})
            receipt(root,fold_state(state,0),('weights.json',))
            self.assertEqual(pending(out,'statistics'),'1,2,3,4')
            (root/'weights.json').write_text('modified')
            with self.assertRaises(ValueError):
                pending(out,'statistics')

    def test_checkpoint_reuse_keeps_archived_bytes_and_policy(self):
        from dmbench.stage6.final_cv.workflow import checkpoint
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = root/'archive'
            new = root/'current'
            state = dict(protocol_id='new',source_paths=dict(legacy=str(old)))
            name = 'padt-physics-first'
            box = old/'training'/name/'selected'
            box.mkdir(parents=True)
            for e in (12,30):
                torch.save(dict(weights={'weight':torch.tensor([e])},identity={'epoch':e}),box/f'e{e}.pt')
            entries = [dict(epoch=e,file=f'e{e}.pt',model=name,sha256=digest(box/f'e{e}.pt'),
                            categories=['final' if e==30 else 'best_pixel']) for e in (12,30)]
            dest = new/'training'/name/'result'
            dest.mkdir(parents=True)
            write_json(dest/'catalog.json',dict(reused=True,entries=entries))
            receipt(dest,state,('catalog.json',))
            def verify():
                return checkpoint(new,state,name,'final')
            w,entry = verify()
            self.assertEqual(entry['epoch'],30)
            self.assertEqual(w['weight'].item(),30)
            (box/'e30.pt').write_bytes(b'altered')
            with self.assertRaises(ValueError):
                verify()

    def test_example_selection_and_identical_limits(self):
        idx = split(self.meta,1)['outer']
        x = self.source.maps[idx,0]
        cases = figures.examples(x,self.meta,idx,1)
        self.assertEqual([r['rank'] for r in cases],[0,1,1])
        self.assertTrue(all(r['projection']==0 for r in cases))
        config = figures.limits(np.ones((100,100)),np.ones((100,100)))
        self.assertEqual([(a.vmin,a.vmax) for a in config],[(-1e-6,1e-6)]*4)

    def test_report_html_has_order_and_relative_figure_paths(self):
        fake = {k:[] for k in ('per_cross_section','tv_ablation','balance_ablation','individual_loss_ablation',
                               'multi_objective_ablation','per_fold','paired_comparisons',
                               'loss_coefficients','physical_response_contrasts','historical_context')}
        fake['overall'] = [dict(model='identity',n_halos=1,**dict.fromkeys(METRICS,.1))]
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            report.render(tmp,{'smoke':True},fake,[],[{}]*5)
            page = (tmp/'index.html').read_text()
            self.assertIn('Development smoke test',page)
            self.assertIn('figures/ablation/tv.png',page)
            offsets = [page.index(s) for s in ('Overall core benchmark table','Prediction comparison maps',
                                                'Physical response versus cross-section','Supplementary diagnostics',
                                                'Experimental provenance and limitations')]
            self.assertEqual(offsets,sorted(offsets))

    def test_submission_guards(self):
        script = (CONFIG.parents[1]/'scripts/submit_stage6_final_cv.sh').read_text()
        self.assertIn('already has active jobs',script)
        self.assertIn('--array="$list%4"',script)
        self.assertIn('afterok:',script)
        self.assertIn('--kill-on-invalid-dep=yes',script)
        self.assertIn('flock -n',script)


if __name__=='__main__':
    unittest.main()
