"""Focused checks for the controlled screen, including epoch and role boundaries."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dmbench.geometry import Geometry
from dmbench.io import digest, read_json, write_json
from dmbench.neural import save_checkpoint
from dmbench.stage5.experiment import receipt
from dmbench.stage5_cv.metrics import Evaluation, METRICS
from dmbench.stage6.padt.model import RADIAL
from dmbench.stage6.padt.physics import Objectives, normalize_numpy
from dmbench.stage6.padt.protocol import fit_statistics
from dmbench.stage6.padt_v2.evaluate import records, run
from dmbench.stage6.padt_v2.protocol import CONFIG, MATCHED, DevelopmentMaps, roles
from dmbench.stage6.padt_v2.report import render
from dmbench.stage6.padt_v2.selection import choose, eligibility, picks, radial_decision
from dmbench.stage6.padt_v2.train import fit, model_for, optimizer_for, read_checkpoint, train
from dmbench.stage6.source import FoldSource


class PADTv2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = read_json(CONFIG)
        cls.geo = Geometry()
        folds = np.repeat([0,0,1,1,1,2,2,2,3,3,3,4,4,-1], 3)
        n = len(folds)
        cls.meta = dict(row=np.arange(n)+1200, fold=folds, projection=np.tile(np.arange(3),n//3),
                        halo=np.repeat(np.arange(n//3),3))
        rng = np.random.default_rng(433)
        x = np.exp(3-cls.geo.radius/25+rng.normal(0,.18,(n,100,100))).astype(np.float32)
        y = np.stack([x*(1-k*.09*np.exp(-cls.geo.radius/12)) for k in (1,2,3)],1).astype(np.float32)
        y *= rng.uniform(.91,1.09,(n,3,1,1)).astype(np.float32)
        maps = np.concatenate((x[:,None],y),1)
        maps[folds<0] = np.nan
        cls.source = FoldSource(DevelopmentMaps(maps,folds), cls.meta, np.arange(6), y[:6], cls.geo, {}, {})
        cls.rows = dict(fit=cls.meta['row'][(folds>=1)&(folds<=3)].tolist(), monitor=cls.meta['row'][folds==4].tolist(),
                        calibration=cls.meta['row'][:3].tolist(), assessment=cls.meta['row'][3:6].tolist())
        cls.roles = roles(cls.source,cls.rows,True)
        cls.stats = fit_statistics(cls.source,cls.roles['fit'],cls.cfg)
        cls.baseline = dict(zip(METRICS, (10.,20.,.5,2.,.1)))

    def test_frozen_roles_exclude_heldout_and_require_complete_triplets(self):
        sets = [set(self.meta['halo'][v]) for v in self.roles.values()]
        self.assertEqual([len(s) for s in sets],[9,2,1,1])
        self.assertEqual(len(set.union(*sets)),13)
        with self.assertRaisesRegex(ValueError,'development density'):
            self.source.maps[np.flatnonzero(self.meta['fold']<0),1:]
        with self.assertRaisesRegex(ValueError,'development density'):
            self.source.maps[:]
        with self.assertRaises(ValueError):
            roles(self.source, dict(self.rows, assessment=self.rows['calibration']), True)
        invalid = self.rows['fit'].copy()
        invalid[-1] = invalid[-2]
        with self.assertRaises(ValueError):
            roles(self.source, dict(self.rows, fit=invalid), True)

    def test_formal_partition_with_shared_cache_metadata(self):
        frozen = {}
        fold = np.repeat([0,0,1,2,3,4,-1],np.array([83,83,167,167,167,167,208])*3)
        ids = np.arange(len(fold))*2+100
        meta = dict(row=ids, fold=fold, halo=np.arange(len(ids))//3, projection=np.arange(len(ids))%3)
        src = FoldSource(None,meta,np.flatnonzero(fold==0),None,self.geo,{}, {})
        for role, use in [('fit',np.isin(fold,[1,2,3])),('monitor',fold==4),
                          ('calibration', np.arange(len(ids))<249),
                          ('assessment',(fold==0)&(np.arange(len(ids))>=249))]:
            frozen[role] = ids[use].tolist()
        got = roles(src,frozen,False)
        self.assertEqual([len(rows) for rows in got.values()],[1503,501,249,249])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(got.values()))), np.flatnonzero(fold>=0))

    def test_controlled_initial_weights_and_annular_physics(self):
        x = torch.from_numpy(self.source.maps[np.array([0,1]),:1])
        y = torch.from_numpy(self.source.maps[np.array([0,1]),1:])
        matched = model_for(MATCHED,self.cfg,self.stats,'cpu')
        fixed = model_for('padt-fixed',self.cfg,self.stats,'cpu')
        adaptive = model_for('padt-adaptive',self.cfg,self.stats,'cpu')
        standalone = model_for(RADIAL,self.cfg,self.stats,'cpu')
        p,factors = fixed(x)
        q,factors2 = adaptive(x)
        torch.testing.assert_close(p,q,rtol=0,atol=0)
        torch.testing.assert_close(factors,factors2,rtol=0,atol=0)
        prior,_ = normalize_numpy(np.broadcast_to(x.numpy(),p.shape),x[:,0].numpy(),
                                  np.array(self.stats['prior']),self.geo)
        np.testing.assert_allclose(p.detach().numpy(),prior,rtol=3e-6)
        torch.testing.assert_close(fixed.annular.profile(p),fixed.annular.profile(x)*fixed.expert(x),
                                   rtol=2e-6,atol=1e-6)
        for name in (MATCHED,RADIAL,*self.cfg['objectives']):
            model = model_for(name,self.cfg,self.stats,'cpu')
            result,_ = model(x)
            self.assertEqual(tuple(result.shape),(2,3,100,100))
            self.assertTrue(torch.isfinite(result).all() and (result>0).all())
            with self.assertRaises(ValueError):
                model(x.repeat(1,3,1,1))
            if hasattr(model,'unet'):
                torch.testing.assert_close(model.unet.state_dict(),matched.unet.state_dict(),rtol=0,atol=0)
            if hasattr(model,'expert'):
                torch.testing.assert_close(model.expert.state_dict(),standalone.expert.state_dict(),rtol=0,atol=0)
            if hasattr(model,'detail'):
                torch.testing.assert_close(model.detail.state_dict(),adaptive.detail.state_dict(),rtol=0,atol=0)
        Objectives(adaptive.annular,2.)(x,y,q).sum().backward()
        for layer in (adaptive.unet.head,adaptive.detail[-1],adaptive.expert.net[-1]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(float(layer.weight.grad.abs().sum()),0.)

    def test_transfer_branches_and_cosine_rates(self):
        accepted = radial_decision(100.,98.,self.cfg)
        self.assertTrue(accepted['accepted'])
        rejected = radial_decision(100.,98.001,self.cfg)
        self.assertFalse(rejected['accepted'])
        self.assertIsNone(radial_decision(0.,2.,self.cfg)['relative_improvement'])
        radial = model_for(RADIAL,self.cfg,self.stats,'cpu')
        with torch.no_grad():
            radial.expert.net[-1].bias.fill_(.05)
        for name in self.cfg['objectives']:
            loaded = model_for(name,self.cfg,self.stats,'cpu',radial.expert.net.state_dict())
            torch.testing.assert_close(loaded.expert.net.state_dict(),radial.expert.net.state_dict(),rtol=0,atol=0)
            fresh = model_for(name,self.cfg,self.stats,'cpu')
            self.assertEqual(torch.count_nonzero(fresh.expert.net[-1].bias),0)
            torch.testing.assert_close(loaded.unet.state_dict(),fresh.unet.state_dict(),rtol=0,atol=0)
        for decision, radial_lr in [(accepted,.0001),(rejected,.001)]:
            optimizer, cosine = optimizer_for(loaded,self.cfg,decision)
            np.testing.assert_allclose([g['lr'] for g in optimizer.param_groups],[.001,radial_lr,.001])
            for _ in range(30):
                optimizer.step()
                cosine.step()
            np.testing.assert_allclose([g['lr'] for g in optimizer.param_groups],[.00001,radial_lr*.01,.00001],
                                       rtol=1e-14,atol=0.)

    def test_exact_matrix_and_tv_benchmark(self):
        self.assertEqual(list(self.cfg['objectives'].values()),[
            [1,0,0,0,0],[1,0,0,0,0],[1,.1,0,0,0],[1,.1,.1,0,0],[1,.1,.5,0,0],[1,.1,.5,.1,.1]])
        data = self.source.maps[np.array([0,1])]
        x,y = data[:,:1],data[:,1:]
        p = np.roll(y,1,axis=-1)
        expected = Evaluation(x[:,0],y,self.geo).compare(p)[0][...,1].mean()
        model = model_for('padt-physics',self.cfg,self.stats,'cpu')
        actual = Objectives(model.annular,2.)(*(torch.from_numpy(v) for v in (x,y,p)))
        self.assertAlmostEqual(float(actual[2]),expected,places=4)

    def test_physics_checkpoint_tie_break_and_unavailability(self):
        r = self.baseline
        hist = []
        for epoch, vals in enumerate([r,dict(r,log10_mae=.09),dict(r,log10_mae=.09),dict(r,log10_mae=.2)],1):
            hist.append(dict(epoch=epoch,metrics=vals,physics=eligibility(vals,r,self.cfg['promotion'])))
        self.assertEqual(picks(hist,spatial=True),dict(final=4,best_pixel=2,best_physics=2))
        undefined = dict(r,radial_change_mae_pp=0.)
        for row in hist:
            row['physics'] = eligibility(row['metrics'],undefined,self.cfg['promotion'])
            self.assertIn('reference_radial_change_mae_pp_nonpositive',row['physics']['reasons'])
        self.assertIsNone(picks(hist,spatial=True)['best_physics'])
        self.assertFalse(eligibility(dict(r,delta_correlation=None),r,self.cfg['promotion'])['eligible'])

    def test_candidate_calibration_threshold_ties_and_null(self):
        r = self.baseline
        better = dict(r,tv_response_error_pp=19.)
        candidate = lambda model,epoch,metrics:dict(model=model,epoch=epoch,metrics=metrics,sha256='pinned')
        rows = [candidate('b',1,better),candidate('a',2,better),candidate('a',1,better),
                candidate('failed',1,dict(better,log10_mae=.11)),candidate('no_gain',1,r)]
        selected = choose(rows,r,self.cfg)
        self.assertEqual((selected['selected']['model'],selected['selected']['epoch']),('a',1))
        self.assertIsNone(choose(rows[-2:],r,self.cfg)['selected'])
        self.assertIsNone(choose(rows,dict(r,tv_response_error_pp=0.),self.cfg)['selected'])
        low_w1 = candidate('z',5,dict(better,sliced_wasserstein1_px=1.98))
        self.assertEqual(choose([*rows,low_w1],r,self.cfg)['selected']['model'],'z')

    def test_checkpoint_replay_and_epoch_deduplication(self):
        config = dict(self.cfg,epochs=2,threads=2)
        state = dict(config=config,config_sha256='config',device='cpu',protocol_id='unit',row_sha256=dict(fit='a',monitor='b'))
        refs = dict(radial=radial_decision(1.,1.,config),matched=dict(metrics=self.baseline),hashes={'refs':'abc'})
        source = self.source
        small = dict(fit=self.roles['fit'][:3],monitor=self.roles['monitor'][:3])
        with tempfile.TemporaryDirectory() as directory, patch('dmbench.stage6.padt_v2.train.benchmark',return_value=self.baseline):
            root = Path(directory)
            resumed = root/'restart.pt'
            full = root/'full.pt'
            name = 'padt-adaptive'
            fit(resumed,source,small,state,name,self.stats,'fit',refs,stop=1)
            a = fit(resumed,source,small,state,name,self.stats,'fit',refs)
            b = fit(full,source,small,state,name,self.stats,'fit',refs)
            for key in ('weights','order_rng','snapshots','torch_rng'):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            for key in ('scheduler','picks'):
                self.assertEqual(a[key],b[key])
            torch.testing.assert_close(a['optimizer']['state'],b['optimizer']['state'],rtol=0,atol=0)
            self.assertEqual(a['optimizer']['param_groups'],b['optimizer']['param_groups'])
            for left,right in zip(a['history'],b['history']):
                self.assertEqual({k:v for k,v in left.items() if k!='seconds'},
                                 {k:v for k,v in right.items() if k!='seconds'})
            dest = root/'training'/name
            dest.mkdir(parents=True)
            resumed.rename(dest/'latest.pt')
            cat = train(source,root,state,small,name,self.stats,'fit',refs)
            self.assertEqual(len(cat['entries']),2)
            self.assertEqual(set(cat['entries'][0]['categories']),{'best_pixel','best_physics'})
            self.assertEqual(cat['entries'][1]['categories'],['final'])
            self.assertEqual(len(list((dest/'selected').glob('*.pt'))),2)

    def test_assessment_rejects_changed_hash_before_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            folder = out/'training/padt-fixed/selected'
            folder.mkdir(parents=True)
            identity = dict(model='padt-fixed',epoch=1)
            path = folder/'epoch-01.pt'
            save_checkpoint(path,dict(identity=identity,weights={}))
            info = dict(**identity,file=path.name,sha256=digest(path),categories=['best_pixel'])
            state = dict(protocol_id='unit')
            latest = folder.parent/'latest.pt'
            latest.write_text('resumable state')
            write_json(folder/'catalog.json',dict(entries=[info],latest_sha256=digest(latest)))
            receipt(folder,state,(path.name,'catalog.json'),model='padt-fixed',stats_sha256='fit')
            cal = out/'calibration'
            cal.mkdir()
            write_json(cal/'selection.json',dict(selected=dict(**info,eligible=True)))
            (cal/'selected.sha256').write_text(info['sha256']+'\n')
            receipt(cal,state,('selection.json','selected.sha256'))
            self.assertEqual(read_checkpoint(out,info)['identity'],identity)
            path.write_bytes(b'changed')
            with patch('dmbench.stage6.padt_v2.evaluate.score') as score:
                with self.assertRaises(ValueError):
                    run(self.source,{},out,state,self.roles,self.stats,'fit',{},'assessment')
                score.assert_not_called()

    def test_peak_rates_preserve_undefined_denominators_and_halo_balancing(self):
        scores = np.zeros((3,3,5))
        supplements = np.zeros((3,3,14))
        counts = np.tile([2,4,1,3],(3,3,1))
        counts[0,0] = [0,0,0,0]
        maps, halos = records(scores,supplements,counts,np.arange(3),['halo']*3,np.arange(3),'ref')
        self.assertIsNone(maps[0]['peak_precision'])
        self.assertIsNone(maps[0]['peak_recall'])
        self.assertIsNone(maps[0]['peak_f1'])
        self.assertEqual(maps[1]['peak_precision'],2/3)
        self.assertEqual(maps[1]['peak_recall'],.5)
        self.assertEqual(maps[1]['peak_f1'],4/7)
        self.assertEqual(halos[1]['false_positive_peaks_per_map'],8/9)

    def test_actual_report_has_relative_figures_and_smoke_warning(self):
        from dmbench.io import SIGMAS

        sims = ('identity','unet',MATCHED,'h1','h2-full','p4',RADIAL,'cdm','truth')
        rows = [dict(model=n,sigma=s,n_halos=1,**self.baseline, prediction_tv_response_pp=0.,
                     truth_tv_response_pp=0.,total_density_response_pp=0.,truth_total_density_response_pp=0.,
                     annular_jump_dex=.01,rim_jump_dex=.02) for n in sims for s in SIGMAS]
        profiles = [dict(model=n,sigma=s,radius_px=3.,density=1.,change_pp=0.,signed_bias_pp=0.)
                    for n in sims for s in SIGMAS]
        row = self.source.maps[np.array([0])][0]
        images = {0:{n:row[0] if n=='cdm' else row[1:] for n in sims}}
        terms = dict(zip(('log_mae','radial_mse','tv_response_mae_pp','detail_mae','relative_mass_mae'),[1.]*5))
        history = dict(unet=[dict(epoch=1,metrics=self.baseline,raw_terms=terms,weighted_terms=terms)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            render(root,dict(summary=rows,radial_profiles=profiles,images=images,
                             cases=dict(Low=dict(index=0,row=1200))),history,dict(selected=None),
                   dict(smoke=True,config=self.cfg),'assessment')
            html = (root/'index.html').read_text()
            self.assertIn('Real-development-data smoke test',html)
            self.assertIn('No candidate qualified',html)
            self.assertIn('figures/radial_profiles.png',html)
            for figure in (root/'figures').glob('*.png'):
                self.assertTrue(figure.with_suffix('.pdf').is_file())


if __name__ == '__main__':
    unittest.main()
