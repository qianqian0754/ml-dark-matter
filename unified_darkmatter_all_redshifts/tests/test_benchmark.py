import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import shift

from dmbench.benchmark import ROOT, aggregate, halo_records, paired_records, pending, plan, run_job
from dmbench.data import load_cache, prepare
from dmbench.forensics import oracle_variants, rescale_annuli, run, scale_components, split_annular
from dmbench.geometry import Geometry
from dmbench.inference import fusion, make_prediction
from dmbench.io import read_json, write_json
from dmbench.morphology import Registration


class ScientificBenchmarkTests(unittest.TestCase):
    def test_radial_and_scale_reconstruct_and_oracle_is_positive(self):
        rng = np.random.default_rng(28)
        geo = Geometry((32, 32))
        factor = rng.normal(0., .1, geo.radius.shape)
        radial, angular = split_annular(factor, geo)
        np.testing.assert_allclose(radial + angular, factor, atol=1e-15)
        np.testing.assert_allclose(geo.profile(angular), 0., atol=1e-15)
        np.testing.assert_array_equal(radial[~geo.disk], 0.)
        np.testing.assert_allclose(scale_components(factor).sum(0), factor, atol=1e-15)

        x = 1e7*np.exp(rng.normal(0., .2, geo.radius.shape))
        y = x * np.power(10., factor)
        p = x * np.power(10., factor/2 + .1)
        variants = dict(oracle_variants(x, y, p, geo))
        radial_only = variants['linear_radial_1']
        np.testing.assert_allclose(geo.profile(radial_only), geo.profile(y), rtol=1e-14)
        np.testing.assert_array_equal(radial_only[~geo.disk], p[~geo.disk])
        scale = (radial_only/p)[geo.disk]
        np.testing.assert_allclose(scale, geo.profile(radial_only)[geo.bins]/geo.profile(p)[geo.bins])
        np.testing.assert_allclose(geo.profile(rescale_annuli(p,y,geo,.5)), (geo.profile(y)+geo.profile(p))/2)
        _, expected = split_annular(factor, geo)
        _, observed = split_annular(np.log10(variants['perfect_nonradial_log']/x), geo)
        np.testing.assert_allclose(observed[geo.disk], expected[geo.disk], atol=1e-14)
        self.assertTrue(all((v > 0).all() for v in variants.values()))

    def test_fusion_and_blends_require_predictions_only(self):
        geo = Geometry((24, 24))
        neural = np.random.default_rng(44).lognormal(size=(2, 3, 24, 24))
        forest = np.broadcast_to(2., neural.shape)
        inputs = {'random_forest':forest, 'cnn':neural*.5, 'reference':neural}
        blend = make_prediction('linear', (.5,0.,.5), inputs, geo)
        np.testing.assert_allclose(blend,(forest+neural)/2)
        np.testing.assert_allclose(make_prediction('log', (.5,0.,.5), inputs, geo), np.sqrt(forest*neural))
        p = fusion(neural, forest, geo, .5)
        np.testing.assert_allclose(geo.profile(p), (geo.profile(neural)+geo.profile(forest))/2)
        np.testing.assert_array_equal(p[..., ~geo.disk], neural[..., ~geo.disk])

    def test_registration_recovers_translation_on_held_blocks(self):
        y, x = np.indices((50, 50))
        pattern = np.sin(x/4) + np.cos(y/4) + np.exp(-((x-33)**2+(y-19)**2)/25)
        moving = 10**pattern
        truth = 10**shift(pattern, (1.5, -1), order=1, mode='nearest')
        report = Registration(moving.shape).measure(moving, truth)['translation']
        self.assertGreater(report['improvement_dex'], .1)
        self.assertLess(report['aligned_log_mae'], .002)
        self.assertAlmostEqual(report['shift_px'], np.hypot(1.5,1), places=2)

    def test_pairing_matches_halos_and_gives_equal_weights(self):
        from dmbench.benchmark import METRICS
        records = []
        for model, values in (('a', (1., 4.)), ('b', (2., 2.))):
            for i, value in enumerate(values):
                for replicate in range(1+2*i):
                    records.append(dict(model=model, halo=str(i), fold=i, sigma=.1, redshift=0.,
                                        **{m: value for m in METRICS}))
        table = list(paired_records(list(halo_records(records)), ('b',)))
        row = next(r for r in table if r['metric'] == 'log10_mae' and r['sigma'] == 'all')
        self.assertEqual(row['mean_difference'], .5)
        self.assertEqual(row['paired_halos'], 2)

    def test_synthetic_benchmark_five_folds_and_stage_isolation(self):
        n_halos, size = 28, 24
        n = n_halos*3
        rng = np.random.default_rng(78)
        geometry = Geometry((size, size))
        z = np.repeat([0., .125, .25, .375], n//4)
        maps_x = 1e13*np.exp(-geometry.radius[None]/(4+rng.random((n,1,1)))+rng.normal(0,.05,(n,size,size)))
        change = 1-np.array([.08,.18,.3])[None,:,None,None]*np.exp(-geometry.radius[None,None]/5)
        y = maps_x[:,None]*change*np.exp(rng.normal(0,.035,(n,3,size,size)))
        maps = np.concatenate((maps_x[:,None], y), axis=1)
        raw = dict(mask=np.ones((n,4),bool), redshift=z, match_id=np.repeat(np.arange(n_halos).astype(str),3),
                   projection=np.tile(np.arange(3),n_halos), log10_M200_cdm=14+np.repeat(rng.random(n_halos),3),
                   image_quantity='synthetic fixture')
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src = (root/'synthetic.pkl')
            src.write_bytes(b'synthetic')
            cache, out = root/'cache',root/'benchmark'
            with patch('dmbench.data.load_source',return_value=(raw,maps)):
                prepare(src,cache,'all')
            base = read_json(ROOT/'configs/all_redshifts_rot4_logratio.json')
            base.update(unet_widths=[2,4,8], cnn_width=4, rf_trees=2, rf_jobs=1, rf_pixels_per_map=8, threads=1)
            write_json(root/'base.json',base)
            write_json(root/'spec.json',dict(base_config='base.json',seed=433, epochs=1,
                                            neural=[dict(name='reference',family='unet'),dict(name='cnn',family='cnn')]))
            state = plan(cache,out,root/'spec.json',device='cpu')
            self.assertEqual(len(state['jobs']),20)
            with self.assertRaisesRegex(ValueError,'Pending benchmark jobs'):
                aggregate(cache,out)
            _, metadata, _ = load_cache(cache)
            held = np.flatnonzero(metadata['fold'] == -1)
            with self.assertRaisesRegex(ValueError,'development rows'):
                run(cache,held,y[held],root/'invalid','held',{})
            for job in state['jobs']:
                run_job(cache, out, job['id'])
            self.assertEqual(pending(cache,out,'cpu'),[])
            self.assertEqual(run_job(cache,out,0)['protocol_id'], state['protocol_id'])
            destination = aggregate(cache,out)
            self.assertEqual(aggregate(cache,out),destination)
            with (destination/'stage_01_baselines/per_halo.csv').open(encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            self.assertFalse({r['halo'] for r in rows} & set(metadata['halo'][held]))
            self.assertEqual({int(r['fold']) for r in rows},set(range(5)))
            self.assertTrue((destination/'stage_03_oracles/summary.csv').is_file())
            with (destination/'stage_04_inference/ensembles/crossfit_weights.csv').open(encoding='utf-8-sig') as stream:
                choices = list(csv.DictReader(stream))
            self.assertTrue(all(r['held_meta_fold'] not in r['training_folds'] for r in choices))
            self.assertTrue((destination/'research_summary.html').is_file())
