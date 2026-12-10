"""Scientific invariance, gradient mathematics, and frozen diagnostics transactions."""
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from dmbench.geometry import Geometry
from dmbench.io import read_json, write_json
from dmbench.pipeline import fingerprint
from dmbench.stage5_cv.metrics import METRICS
from dmbench.stage6.padt.model import RADIAL
from dmbench.stage6.padt.physics import TERMS
from dmbench.stage6.padt.protocol import fit_statistics
from dmbench.stage6.padt_v2.gradient_diagnostics import (
    Events, GROUPS, MODELS, freeze_batch, measure, parameter_groups, row_hash, shared_normalization,
    validate_records, verify_batch,
)
from dmbench.stage6.padt_v2.protocol import CONFIG, CONFIG_V2_1, DevelopmentMaps, MATCHED
from dmbench.stage6.padt_v2.selection import choose, eligibility, picks
from dmbench.stage6.padt_v2.train import fit, model_for
from dmbench.stage6.source import FoldSource

PROJECT = CONFIG.parent.parent


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert = nn.Module()
        self.expert.net = nn.Linear(1, 1, bias=False)
        self.unet = nn.Linear(1, 1, bias=False)
        self.detail = nn.Linear(1, 1, bias=False)
        self.register_buffer('buffer', torch.tensor(0.))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        self.buffer.add_(1.)
        random.random()
        np.random.random()
        torch.rand(1)
        torch.rand(1, device=x.device)
        return (self.expert.net.weight.flatten()[0], self.unet.weight.flatten()[0]), None


def analytical(_x, _y, p):
    a,b = p
    return torch.stack((a, a, b, -a, 2*b))


def nonfinite_gradient(_x, _y, p):
    a,b = p
    return torch.stack(((a-a.detach()).sqrt(),a,b,-a,2*b))


class V21Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = read_json(CONFIG_V2_1)
        cls.geo = Geometry()
        rng = np.random.default_rng(433)
        density = np.exp(3-cls.geo.radius/25+rng.normal(0,.18,(12,100,100))).astype(np.float32)
        target = np.stack([density*(1-k*.06*np.exp(-cls.geo.radius/12)) for k in (1,2,3)],1)
        maps = np.concatenate((density[:,None],target),1)
        folds = np.repeat([1,2,4,-1],3)
        maps[folds<0] = np.nan
        cls.meta = dict(row=np.arange(12)+235,halo=np.arange(12)//3,fold=folds,projection=np.arange(12)%3)
        cls.source = FoldSource(DevelopmentMaps(maps,folds),cls.meta,np.array([],dtype=int),None,cls.geo,{}, {})
        cls.groups = dict(fit=np.arange(6),monitor=np.arange(6,9))
        cls.stats = fit_statistics(cls.source,cls.groups['fit'],cls.cfg)
        cls.state = dict(config=dict(cls.cfg, epochs=2,threads=2),config_sha256='new',smoke=True,device='cpu',
                         protocol_id='v2.1-test',rows={role:cls.meta['row'][idx].tolist() for role,idx in cls.groups.items()})
        cls.state['row_sha256'] = {role:fingerprint(rows) for role,rows in cls.state['rows'].items()}
        cls.state['diagnostics'] = freeze_batch(cls.state['rows']['fit'],cls.state['row_sha256']['fit'],True)

    def test_configs_and_identical_initial_models(self):
        old = read_json(CONFIG)
        new = read_json(CONFIG_V2_1)
        self.assertEqual(len([RADIAL,MATCHED,*old['objectives']]),8)
        self.assertEqual(len([RADIAL,MATCHED,*new['objectives']]),9)
        self.assertEqual(new['objectives'].pop('padt-physics-first'),[.3,.5,1.,.5,.2])
        self.assertEqual(new,old)
        first = model_for('padt-physics-first',self.cfg,self.stats,'cpu')
        previous = model_for('padt-physics',self.cfg,self.stats,'cpu')
        torch.testing.assert_close(first.state_dict(),previous.state_dict(),atol=0,rtol=0)
        self.assertEqual([(k,p.shape) for k,p in first.named_parameters()],
                         [(k,p.shape) for k,p in previous.named_parameters()])

    def test_pinned_forward_and_loss_files(self):
        # SHA-256 of each file at a11a6b5651853ccaecbd2a8d914a056e5aad7b58.
        expected = {'model.py':'80bab1ed36e657446e40bfcac75b67ec020dadbb646c8f7552c649731ca754a6',
                    'physics.py':'9567f4535960d36edc9e3065dccad60a0ddebde84f990dc3f352d0f559bc6e89'}
        for name,digest in expected.items():
            path = PROJECT/'dmbench/stage6/padt'/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)

    def test_exact_fit_sampling_and_schedule(self):
        fit = np.flip(np.arange(500,2003,dtype=np.int64))
        expected = np.sort(np.random.default_rng(433).choice(np.sort(fit),size=16,replace=False))
        batch = freeze_batch(fit,'fit-digest',False)
        np.testing.assert_array_equal(batch['row_ids'],expected)
        self.assertEqual(batch['diagnostic_row_hash'],hashlib.sha256(expected.astype('<i8').tobytes()).hexdigest())
        self.assertEqual(batch['epochs'],[1,5,15,30])
        self.assertEqual(freeze_batch(np.arange(5),'small',True)['epochs'],[1,2])
        self.assertEqual(freeze_batch(np.arange(5),'small',True)['row_count'],5)
        altered = dict(batch,row_ids=[*expected[:-1],3000],diagnostic_row_hash=row_hash([*expected[:-1],3000]))
        with self.assertRaises(ValueError):
            verify_batch(altered,fit,'fit-digest',False)
        with self.assertRaises(ValueError):
            self.source.maps[np.array([9])]

    def test_analytical_norms_alignment_and_group_coverage(self):
        model = Toy()
        params, groups = parameter_groups(model)
        self.assertEqual(tuple(groups),GROUPS)
        self.assertEqual(len(params),3)
        self.assertEqual(groups['all'],(0,1,2))
        norm, align = measure(model,analytical,torch.zeros((4,4,1,1)),[1.,2.,1.,1.,0.],[2.,1.,3.,2.,1.],{})
        def group(rows,key):
            return {r[key]:r for r in rows if r['parameter_group']=='all'}
        g = group(norm,'loss_name')
        a = group(align,'physical_loss_name')
        self.assertEqual([g[k]['weighted_gradient_l2'] for k in TERMS],[2.,2.,3.,2.,0.])
        self.assertEqual([g[k]['relative_gradient_norm'] for k in TERMS],[2/9,2/9,3/9,2/9,0.])
        self.assertEqual([r['cosine_similarity_with_log_mae'] for r in a.values()],[1.,0.,-1.,None])
        self.assertAlmostEqual(a[TERMS[1]]['total_weighted_gradient_l2'],np.sqrt(13))
        self.assertTrue(all(r['weighted_gradient_l2']==0 and r['relative_gradient_norm'] is None
                            for r in norm if r['parameter_group']=='detail_cnn'))
        self.assertEqual(g[TERMS[-1]]['weighted_loss'],0.)
        self.assertEqual(model.calls,1)
        model.extra = nn.Parameter(torch.zeros(1))
        with self.assertRaises(ValueError):
            parameter_groups(model)
        model.extra.requires_grad_(False)
        model.detail = model.unet
        with self.assertRaises(ValueError):
            parameter_groups(model)

    def test_preserves_parameters_buffers_gradients_optimizer_modes_rng_and_failure(self):
        for device in ['cpu',*(['cuda'] if torch.cuda.is_available() else [])]:
            with self.subTest(device=device):
                model = Toy().to(device)
                optimizer = torch.optim.AdamW(model.parameters())
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,2)
                for p in model.parameters():
                    p.grad = torch.ones_like(p)
                optimizer.step()
                scheduler.step()
                model.detail.eval()
                modes = [m.training for m in model.modules()]
                weights = {k:v.clone() for k,v in model.state_dict().items()}
                gradients = [(p.grad,p.grad.clone()) for p in model.parameters()]
                state = {p:{k:v.clone() for k,v in slot.items()} for p,slot in optimizer.state.items()}
                schedule = scheduler.state_dict()
                for objective in (analytical,nonfinite_gradient):
                    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
                    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                    args = (model,objective,torch.zeros((4,4,1,1),device=device),[1.]*5,[1.]*5,dict(model_id='toy',epoch=5))
                    if objective is nonfinite_gradient:
                        with self.assertRaisesRegex(FloatingPointError,"toy.*5.*log_mae"):
                            measure(*args)
                    else:
                        measure(*args)
                    self.assertEqual(random.getstate(),py)
                    np.testing.assert_equal(np.random.get_state(),np_state)
                    torch.testing.assert_close(torch.get_rng_state(),cpu,atol=0,rtol=0)
                    if cuda:
                        torch.testing.assert_close(torch.cuda.get_rng_state_all(),cuda,atol=0,rtol=0)
                    self.assertEqual([m.training for m in model.modules()],modes)
                    torch.testing.assert_close(model.state_dict(),weights,atol=0,rtol=0)
                    self.assertEqual(schedule,scheduler.state_dict())
                    for p,(grad,val) in zip(model.parameters(),gradients):
                        self.assertIs(p.grad,grad)
                        torch.testing.assert_close(p.grad,val,atol=0,rtol=0)
                        torch.testing.assert_close(optimizer.state[p],state[p],atol=0,rtol=0)

    def test_actual_fit_noninterference_replay_recovery_and_scales(self):
        data = self.state
        reference = dict(zip(METRICS,(100.,100.,0.,100.,100.)))
        refs = dict(matched=dict(metrics=reference),radial=dict(accepted=False,learning_rate=.001,min_learning_rate=1e-5),
                    hashes={'tested':'fixture'})
        name = 'padt-physics-first'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            norm = shared_normalization(root,data,self.stats,'fit-stats',True)
            ref = torch.tensor(self.stats['loss_reference']).clamp_min(1e-6)
            self.assertEqual(norm['scales'],(ref[0]/ref).tolist())
            tampered = dict(norm,scales=[.5]*5)
            path = root/'fit/latest.pt'
            args = (self.source,self.groups,data,name,self.stats,'fit-stats',refs)
            with self.assertRaisesRegex(ValueError,'shared normalization'):
                fit(path,*args,normalization=tampered,stop=1)
            a = fit(path,*args,normalization=norm,stop=1)
            events = Events(path.parent/'diagnostics',data,name,self.source,norm)
            original = events.read(1,a['diagnostic_events'][1])
            events.path(1).unlink()
            # An event written ahead of a committed state cannot suppress the next event.
            write_json(events.path(2),{'aborted':True})
            a = fit(path,*args,normalization=norm)
            self.assertEqual(sorted(a['diagnostic_events']),[1,2])
            self.assertEqual(events.read(1,a['diagnostic_events'][1])['norms'],original['norms'])
            self.assertEqual(len(list(events.folder.glob('epoch-*.json'))),2)
            plain = {k:v for k,v in data.items() if k!='diagnostics'}
            (root/'plain').mkdir()
            b = fit(root/'plain/latest.pt',self.source,self.groups,plain,name,self.stats,'fit-stats',refs)
            torch.testing.assert_close(a['weights'],b['weights'],atol=0,rtol=0)
            torch.testing.assert_close(a['optimizer']['state'],b['optimizer']['state'],atol=0,rtol=0)
            torch.testing.assert_close(a['order_rng'],b['order_rng'],atol=0,rtol=0)
            self.assertEqual(a['picks'],b['picks'])
            self.assertEqual([r['metrics'] for r in a['history']],[r['metrics'] for r in b['history']])
            first_hash = events.path(1).read_bytes()
            fit(path,*args,normalization=norm)
            self.assertEqual(events.path(1).read_bytes(),first_hash)
            self.assertEqual(len(events.read(2,a['diagnostic_events'][2])['alignment']),16)

    def test_record_totals_and_unique_keys(self):
        norm, align, identities = [], [], []
        for name in MODELS:
            for epoch in (1,5,15,30):
                identity = dict(protocol_id='test',model_id=name,epoch=epoch,diagnostic_row_hash='same')
                weights = self.cfg['objectives'][name]
                pair = measure(Toy(),analytical,torch.zeros((3,4,1,1)),weights,[1.]*5,identity)
                identities.append(identity)
                norm.extend(pair[0])
                align.extend(pair[1])
        self.assertEqual((len(norm),len(align)),(400,320))
        validate_records(norm,align,identities,self.state,[1.]*5)
        with self.assertRaisesRegex(ValueError,'duplicate keys'):
            validate_records([*norm[:-1],norm[0]],align,identities,self.state,[1.]*5)

    def test_physics_first_selection_uses_original_metrics_only(self):
        metrics = dict(zip(METRICS, (10.,10.,.7,1.,.06)))
        improvement = dict(metrics,radial_change_mae_pp=9.)
        policy = self.cfg['promotion']
        good = eligibility(improvement,metrics,policy)
        hist = [dict(epoch=1,metrics=metrics,physics=eligibility(metrics,metrics,policy)),
                dict(epoch=2,metrics=improvement,physics=good)]
        self.assertEqual(picks(hist,spatial=True),dict(best_pixel=1,best_physics=2,final=2))
        rows = [dict(model='padt-physics',epoch=1,metrics=metrics),
                dict(model='padt-physics-first',epoch=2,metrics=improvement,gradient_norm=1e40)]
        self.assertEqual(choose(rows,metrics,self.cfg)['selected']['model'],'padt-physics-first')
        rows[1]['metrics']['log10_mae'] = .2
        self.assertIsNone(choose(rows,metrics,self.cfg)['selected'])

    def test_cluster_array_keeps_original_six_adds_exactly_one(self):
        submit = (PROJECT/'scripts/submit_stage6_padt_v2.sh').read_text()
        worker = (PROJECT/'scripts/slurm_stage6_padt_v2.sh').read_text()
        self.assertIn('v2) spatial_array=0-5%3',submit)
        self.assertIn('v2.1) spatial_array=0-6%3',submit)
        self.assertIn('variants+=(padt-physics-first)',worker)
        self.assertIn('--kill-on-invalid-dep=yes',submit)
        self.assertIn('afterok:',submit)


if __name__ == '__main__':
    unittest.main()
