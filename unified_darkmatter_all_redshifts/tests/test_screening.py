"""Controlled screening, augmentation, numerical objectives and validation archives."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dmbench.data import d4_numpy, load_cache, partitions, prepare
from dmbench.diagnostics import Diagnostics, diagnose, ensemble, load_predictions, save_predictions
from dmbench.geometry import Geometry
from dmbench.io import read_json, write_json
from dmbench.models import make_model, paired_d4
from dmbench.neural import load, pixel_objective, predict, radial_objective, train
from dmbench.screening import ROOT, evaluate_expansion, historical_folds, pareto, run_screen, screen_plan
from dmbench.transforms import Transform


def maps_for(n, size=16):
    rng = np.random.default_rng(433)
    x = np.exp(rng.normal(25., .4, (n, size, size)))
    y = x[:, None] * np.exp(rng.normal(-.1, .15, (n, 3, size, size)))
    return np.concatenate((x[:, None], y), axis=1)


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.matrix = ROOT/'configs/screening_v1.json'
        self.config = read_json(ROOT/'configs/all_redshifts_rot4_logratio.json')

    def test_conditioning_uses_training_rows_and_preserves_sample_order(self):
        maps = maps_for(4)
        meta = dict(redshift=np.array([0., .25, .375, 2.]), mass=np.array([14., 16., 15., 40.]))
        tr = np.array([1, 0])
        tf = Transform.fit(maps, tr, meta, ('redshift', 'mass'))
        self.assertEqual(tf.conditioning, {'redshift': [.125, .125], 'mass': [15., 1.]})
        maps[2:] *= 50
        self.assertEqual(tf, Transform.fit(maps, tr, meta, ('redshift', 'mass')))
        ix = np.array([2, 0, 1])
        x = tf.input(maps[ix, 0], Geometry((16, 16)).radius, {k: v[ix] for k, v in meta.items()})
        self.assertEqual(x.shape, (3, 4, 16, 16))
        np.testing.assert_array_equal(x[:, 2, 3, 5], [2., -1., 1.])
        np.testing.assert_array_equal(x[:, 3, 8, 5], [0., -1., 1.])
        with self.assertRaisesRegex(ValueError, 'Inference requires'):
            tf.input(maps[:, 0])
        for kind in ('log_ratio', 'linear_delta', 'relative'):
            np.testing.assert_allclose(tf.decode(maps[:, 0], tf.target(maps[:, 0], maps[:, 1:], kind), kind),
                                       maps[:, 1:], rtol=2e-6)

    def test_weighted_and_radial_losses(self):
        maps = maps_for(4)
        tf = Transform.fit(maps, np.arange(4))
        geo = Geometry((16, 16))
        x = torch.from_numpy(tf.input(maps[:, 0], geo.radius))
        rings = torch.from_numpy(geo.matrix.reshape(len(geo.counts), -1))
        for kind in ('log_ratio', 'linear_delta', 'relative'):
            y = torch.from_numpy(tf.target(maps[:, 0], maps[:, 1:], kind))
            q = (y + .03).requires_grad_()
            torch.testing.assert_close(pixel_objective(q, y), pixel_objective(q, y, torch.ones(16, 16)))
            loss = radial_objective(x, q, y, tf, kind, rings)
            loss.backward()
            self.assertGreater(loss.item(), 0)
            self.assertTrue(torch.isfinite(q.grad).all())
            torch.testing.assert_close(radial_objective(x, y, y, tf, kind, rings), torch.tensor(0.))
        a = torch.zeros(2, 3, 16, 16)
        b = a.clone()
        b[..., 0, 0] = 1
        weights = torch.ones(16, 16)
        weights[0, 0] = 10
        self.assertAlmostEqual(pixel_objective(a, b, weights).item(), 10/265)

    def test_batched_rotations_and_tta_equivariance(self):
        maps = maps_for(3)
        x = maps[:, 0]
        values = torch.arange(8*16**2).reshape(8, 1, 16, 16)
        rotated, paired = paired_d4(values, values+30, torch.arange(8))
        for k in range(8):
            np.testing.assert_array_equal(rotated[k], d4_numpy(values[k].numpy(), k))
        torch.testing.assert_close(rotated+30, paired)
        for k in range(4):
            torch.testing.assert_close(torch.rot90(rotated[k], -k, (-2, -1)), values[k])

        class Directional(torch.nn.Module):
            def forward(self, features):
                return (.1 * (features[:, :1].roll(1, -1) + features[:, 2:3])).expand(-1, 3, -1, -1)

        geo = Geometry((16, 16))
        md = {'redshift': np.array([0., .125, .375])}
        tf = Transform.fit(maps, np.arange(3), md, ('redshift',))
        p, _ = predict(Directional(), x, tf, 'log_ratio', geo, self.config, metadata=md, tta='log')
        line, _ = predict(Directional(), x, tf, 'log_ratio', geo, self.config, metadata=md, tta='linear')
        self.assertTrue((line >= p * (1-1e-14)).all())
        self.assertGreater(np.max(line / p), 1.0001)
        for turn in range(4):
            px, _ = predict(Directional(), np.rot90(x, turn, (-2, -1)), tf, 'log_ratio', geo, self.config,
                            metadata=md, tta='log')
            np.testing.assert_allclose(p, np.rot90(px, -turn, (-2, -1)), rtol=1e-12)

    def test_diagnostics_exact_identity_and_phase_information(self):
        geo = Geometry((100, 100))
        diag = Diagnostics(geo)
        r = geo.radius
        angle = np.arctan2(*np.indices(r.shape) - geo.center[:, None, None])
        x = np.ones_like(r)
        true = .1*np.cos(r/8) + .1*np.cos(3*angle)
        y = x * (1+true)
        metric, arrays = diag.measure(x, y, y)
        self.assertEqual(metric['radial_change_mae_pp'], 0.)
        self.assertEqual(metric['central_bias_pp'], 0.)
        self.assertEqual(metric['delta_l1_skill'], 1.)
        np.testing.assert_allclose(arrays[3], 1.)
        np.testing.assert_allclose(arrays[4][-5:, 2:], 1.)
        identity, fields = diag.measure(x, y, x)
        self.assertIsNone(identity['delta_correlation'])
        self.assertIsNone(identity['angular_correlation'])
        self.assertEqual(identity['delta_l1_skill'], 0.)
        self.assertTrue(np.isnan(fields[3]).all())
        changed = .1*np.cos(r/8) - .1*np.cos(3*angle)
        self.assertLess(diag.measure(x, y, x * (1+changed), full=False)['angular_correlation'], -.9)
        calibration = diag.spectrum(true, -2*true)
        np.testing.assert_allclose(calibration[-5:, 2], 4.)
        np.testing.assert_allclose(calibration[-5:, 3], -1.)

    def test_screen_planning_cohort_integrity_and_old_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out/'source'
            source.write_bytes(b'test')
            n = 72
            raw = dict(mask=np.ones((n, 4), bool), redshift=np.repeat([0., .125], n//2),
                       match_id=np.tile(np.repeat([f'halo{i}' for i in range(12)], 3), 2),
                       projection=np.tile([0, 1, 2], n//3), log10_M200_cdm=np.repeat(np.arange(n//3)+13., 3))
            maps = maps_for(n)
            with patch('dmbench.data.load_source', return_value=(raw, maps)):
                _, meta, _ = prepare(source, out/'cache', 'all')
            plan = screen_plan(out/'cache', out/'planned', self.matrix, device='cpu', smoke=True)
            self.assertEqual([j['name'] for j in plan['jobs']][:4], ['reference', 'radial', 'core', 'conditioning'])
            self.assertEqual(len({j['name'] for j in plan['jobs']}), 5)
            tr, va = partitions(meta, 0)
            self.assertTrue(set(plan['jobs'][0]['train_rows']).issubset(set(meta['row'][tr])))
            validation = plan['jobs'][0]['validation_rows']
            self.assertEqual(len(validation), 6)
            self.assertTrue(set(validation).issubset(set(meta['row'][va])))
            for job in plan['jobs']:
                cfg = job['config']
                cin = 4 if job['name'] == 'conditioning' else 2
                model = make_model('unet', cfg)
                q = model(torch.rand(2, cin, 16, 16))
                self.assertEqual(tuple(q.shape), (2, 3, 16, 16))
                target = torch.ones_like(q)
                pixel_objective(q, target).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            model = make_model('unet', self.config)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 118163)
            transform = Transform.fit(maps, tr)
            torch.save(dict(weights=model.state_dict(), family='unet', config=self.config,
                            transform=transform.to_dict()), out/'legacy.pt')
            restored, restored_tf, _ = load(out/'legacy.pt')
            torch.testing.assert_close(restored(torch.ones(1, 2, 16, 16)), model(torch.ones(1, 2, 16, 16)))
            self.assertEqual(transform, restored_tf)
            meta['row'][0] = meta['row'][1]
            np.savez(out/'cache/cohort.npz', **meta)
            with self.assertRaisesRegex(ValueError, 'Duplicate source rows'):
                load_cache(out/'cache')

    def test_resume_replays_schedule_batches_and_exact_weights(self):
        maps = maps_for(12)
        meta = dict(row=np.arange(12), halo=np.repeat(np.arange(4), 3))
        geo = Geometry((16, 16))
        tr, va = np.arange(9), np.arange(9, 12)
        config = dict(self.config, device='cpu', threads=1, max_epochs=4, batch_size=8, profile=True,
                      unet_widths=[4, 8, 12], early_stopping=False, validation_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            full, partial = Path(tmp)/'full', Path(tmp)/'partial'
            for folder, stop in ((full, 4), (partial, 2), (partial, 4)):
                train(maps, meta, tr, va, geo, config, 'unet', 'log_ratio', 433, folder,
                      radial_weight=.1, stop_epoch=stop, resumable=True)
            a = torch.load(full/'latest.pt', weights_only=True)
            b = torch.load(partial/'latest.pt', weights_only=True)
            for key in a['weights']:
                torch.testing.assert_close(a['weights'][key], b['weights'][key], rtol=0, atol=0)
            uninterrupted, continued = a['progress'][-1], b['progress'][-1]
            for pa, pb in zip(uninterrupted, continued):
                for key in ('learning_rate', 'validation_score', 'optimizer_steps', 'training_objective'):
                    self.assertEqual(pa[key], pb[key])
            self.assertIsNone(continued[0]['validation_score'])
            self.assertEqual(continued[-1]['optimizer_steps'], 20)

    def test_dataset_expansion_locks_heldout_and_matches_step_budget(self):
        n = 72
        raw = dict(mask=np.ones((n, 4), bool), redshift=np.repeat([0., .125], n//2),
                   match_id=np.tile(np.repeat([f'halo{i}' for i in range(12)], 3), 2),
                   projection=np.tile([0, 1, 2], n//3), log10_M200_cdm=np.repeat(np.arange(n//3)+13., 3))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out/'source'
            source.write_bytes(b'synthetic expansion')
            with patch('dmbench.data.load_source', return_value=(raw, maps_for(n))):
                prepare(source, out/'all', 'all')
                prepare(source, out/'z0', 0.)
            base = dict(self.config, unet_widths=[4, 8, 12], max_epochs=1, threads=1)
            spec = dict(read_json(self.matrix), base_config='base.json', screening_epochs=1)
            write_json(out/'base.json', base)
            write_json(out/'matrix.json', spec)
            with patch('dmbench.screening.historical_folds', side_effect=lambda meta, cohort: historical_folds(
                    meta, cohort, out/'z0/manifest.csv', out/'z0/cohort.json')):
                plan = screen_plan(out/'all', out/'runs', out/'matrix.json', protocol='expansion', device='cpu')
            a, b = plan['jobs']
            self.assertEqual(a['validation_rows'], b['validation_rows'])
            self.assertTrue(set(a['train_rows']) < set(b['train_rows']))
            self.assertTrue(set(b['train_rows']).isdisjoint(plan['heldout_rows']))
            left = run_screen(out/'all', out/'runs', 0)
            right = run_screen(out/'all', out/'runs', 1)
            self.assertEqual(left['optimizer_steps'], right['optimizer_steps'])
            evaluate_expansion(out/'all', out/'runs', out/'test')
            _, _, meta, predictions = load_predictions(out/'test/predictions.npz', 'test')
            self.assertEqual(meta['row'].tolist(), plan['heldout_rows'])
            self.assertEqual(set(predictions), {'z0_only', 'all_redshifts'})
            with self.assertRaisesRegex(ValueError, 'Historical test is already locked'):
                evaluate_expansion(out/'all', out/'runs', out/'second_test')

    def test_archive_diagnostics_and_validation_only_ensemble(self):
        maps = maps_for(3, 32)
        x, y = maps[:, 0], maps[:, 1:]
        ix = np.arange(3)
        meta = dict(row=ix, halo=np.array(['h', 'h', 'h']), projection=ix,
                    redshift=np.zeros(3), mass=np.full(3, 14.))
        identity = np.broadcast_to(x[:, None], y.shape)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            archive = out/'validation.npz'
            save_predictions(archive, maps, meta, ix, {'unet': y, 'random_forest': identity})
            test_archive = out/'test.npz'
            save_predictions(test_archive, maps, meta, ix, {'unet': y}, 'test')
            with self.assertRaisesRegex(ValueError, 'partition'):
                load_predictions(test_archive, 'validation')
            ensemble(archive, archive, out/'ensemble')
            self.assertEqual(read_json(out/'ensemble/ensemble.json')['selected_unet_weight'], 1.)
            with patch('dmbench.diagnostics.plot_diagnostics'):
                diagnose(archive, out/'diagnostics', 'validation')
            with (out/'diagnostics/regions.csv').open(encoding='utf-8-sig') as stream:
                row = next(r for r in csv.DictReader(stream) if r['region'] == 'core')
                self.assertEqual(int(row['n_pixels']), 3 * int(row['pixels_per_map']))
            best = read_json(out/'ensemble/ensemble.json')['combinations'][-1]['overall']
            worse = dict(best, log10_mae=best['log10_mae']+1)
            self.assertEqual(pareto([dict(experiment='a', overall=best), dict(experiment='b', overall=worse)]), ['a'])


if __name__ == '__main__':
    unittest.main()
