import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dmbench.geometry import Geometry
from dmbench.io import digest, write_json
from dmbench.metrics import score_map
from dmbench.models import paired_d4
from dmbench.stage5.experiment import (fit_expert, load_predictor, pixel_radial, prepare,
                                       run_refinement, select_alpha)
from dmbench.stage5.explore import ENSEMBLES, EXPERTS, fold_analysis
from dmbench.stage5.model import Refinement, VARIANTS, calibrate, diffusion_condition, refine_batch
from dmbench.stage5.protocol import audit_partitions, base_config, partitions, plan
from dmbench.stage5.report import report
from dmbench.stage5.train import Objective, fit, replay


def datasets():
    y, x = np.indices((100, 100))
    radius = np.hypot(x-49.5, y-49.5)
    rng = np.random.default_rng(42)
    cdm = (1 + 4*np.exp(-radius/15.)) * rng.lognormal(0, .07, (3, 100, 100))
    truth = np.stack([cdm * (1 + a*np.exp(-radius/20.) - .02*np.sin(x/3.))
                      for a in (-.09, -.17, -.27)], axis=1)
    return cdm, truth


def cache_fixture(out):
    cdm, truth = datasets()
    halo_folds = [-1, 0, 0, 1, 1, 1, 1, 2, 3, 4]
    halo = np.repeat([f'halo{h}' for h in range(len(halo_folds))], 3)
    folds = np.repeat(halo_folds, 3)
    maps = np.tile(np.concatenate([cdm[:, None], truth], axis=1), (len(halo_folds), 1, 1, 1))
    for i in range(len(maps)):
        maps[i] *= 1 + i/200
    maps[folds < 0] = np.nan
    metadata = dict(halo=halo, fold=folds, row=np.arange(len(folds)), redshift=np.zeros(len(folds)),
                    mass=np.ones(len(folds)), projection=np.tile(np.arange(3), len(halo_folds)))
    np.save(out / 'maps.npy', maps)
    np.savez(out / 'cohort.npz', **metadata)
    write_json(out / 'cohort.json', {'smoke': 'synthetic'})
    return metadata


class Stage5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_mixture_identity_positivity_and_gradients(self):
        x, truth = datasets()
        truth = torch.tensor(truth, dtype=torch.float32)
        x = torch.tensor(x, dtype=torch.float32)[:, None]
        base = x.expand(-1, 3, -1, -1)
        objective = Objective(2)
        counts = []
        for variant in VARIANTS:
            model = Refinement(variant, .2, .3)
            counts.append(sum(p.numel() for p in model.parameters()))
            predicted, weights, gate = model(x, base, diagnostics=True)
            tolerance = 0. if variant == 'h2-control' else 2e-6
            torch.testing.assert_close(predicted, base.log10(), rtol=0, atol=tolerance)
            loss = objective.terms(x, truth, base, predicted).sum()
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            estimate, _ = refine_batch(x[:, 0].numpy(), base.numpy(), model, 'cpu', 2)
            self.assertEqual(estimate.shape, (3, 3, 100, 100))
            self.assertTrue(np.isfinite(estimate).all() and (estimate > 0).all())
            if weights is not None:
                self.assertEqual(weights.shape, (3, 3, 4, 100, 100))
                torch.testing.assert_close(weights.sum(2), torch.ones_like(gate))
                self.assertTrue((weights >= 0).all() and (gate > 0).all() and (gate < 1e-5).all())
                self.assertGreater(float(model.operator_logits.bias.grad.abs().sum()), 0.)
                self.assertGreater(float(model.fusion_logits.bias.grad.abs().sum()), 0.)
                with torch.no_grad():
                    model.fusion_logits.bias.fill_(0.)
                activated, weights, gate = model(x, base, diagnostics=True)
                self.assertTrue((gate > 0).all() and (gate <= 1).all())
                self.assertGreater(float((activated - base.log10()).abs().max().detach()), 0.)
                constant = torch.ones_like(x)*3.
                torch.testing.assert_close(model.operators(constant), constant[:, :, None].expand(-1, -1, 4, -1, -1))
        self.assertLess(max(counts)/min(counts), 1.02)
        exact, _ = refine_batch(x[:, 0].numpy(), base.numpy(), None, 'cpu', 2)
        np.testing.assert_array_equal(exact, base.numpy())

    def test_calibration_and_metrics(self):
        x, base = datasets()
        geo = Geometry()
        rf = base * np.linspace(1., 2., 100)[None, None, None, :]
        alpha = np.array([0., .25, 1.])
        fused = calibrate(base, rf, geo, alpha)
        expected_profile = (1-alpha[None, :, None])*geo.profile(base) + alpha[None, :, None]*geo.profile(rf)
        np.testing.assert_allclose(geo.profile(fused), expected_profile, rtol=1e-12)
        np.testing.assert_array_equal(fused[..., ~geo.disk], base[..., ~geo.disk])
        np.testing.assert_array_equal(fused[:, 0], base[:, 0])
        fused_ratio = fused[..., geo.disk]/base[..., geo.disk]
        for k in range(len(geo.bins)):
            ring = fused_ratio[..., geo.bins == geo.bins[k]]
            np.testing.assert_allclose(ring, np.broadcast_to(ring[..., :1], ring.shape), atol=1e-13)
        a, b = pixel_radial(x, base, fused, geo)
        metrics = score_map(x[1], base[1, 2], fused[1, 2], geo)
        self.assertAlmostEqual(a[1, 2], metrics['log10_mae'])
        self.assertAlmostEqual(b[1, 2], metrics['radial_change_mae_pp'])
        table = np.asarray([[[1., 1., 1.], [3., 3., 3.]], [[.9, 1.1, .8], [2., 2., 4.]]])
        self.assertEqual(select_alpha(table, [0., 1.]), [1., 0., 0.])

    def test_phase_a_uses_convex_experts_and_exploratory_complementarity(self):
        x, truth = datasets()
        predictions = {name: truth * np.exp((i+1)*.015*np.sin(x[:, None])) for i, name in enumerate(EXPERTS)}
        scores, correlations = fold_analysis(x, truth, predictions, np.array(['a', 'a', 'a']), Geometry(), [0., .25])
        for weights in ENSEMBLES.values():
            self.assertAlmostEqual(sum(weights.values()), 1.)
            self.assertGreaterEqual(min(weights.values()), 0.)
        for name, estimates in correlations.items():
            np.testing.assert_allclose(estimates, 1., atol=1e-4, err_msg=name)
        np.testing.assert_array_equal(scores['e1'][0], scores['e1/alpha=0'][0])

    def test_paired_augmentation(self):
        a = torch.arange(4*100*100.).reshape(1, 4, 100, 100).repeat(4, 1, 1, 1)
        x, truth = paired_d4(a, a[:, :3]+123., range(4))
        for k in range(4):
            torch.testing.assert_close(x[k], torch.rot90(a[k], k, (-2, -1)))
        torch.testing.assert_close(truth, x[:, :3]+123.)

    def test_checkpoints_replay_and_resume(self):
        x, truth = datasets()
        base = np.repeat(x[:, None], 3, axis=1)
        data = x, base, truth
        monitor = (*data, np.array(['a', 'a', 'a']))
        spec = dict(base_epochs=2, epochs=2, width=8, residual_bound_dex=.1, seed=433,
                    loss_weights=[1., .1, .1, .01])
        cfg = base_config('cpu', spec, True)
        with tempfile.TemporaryDirectory() as tmp:
            split, full = (Path(tmp) / name / 'latest.pt' for name in ('split', 'full'))
            fit(split, 'h2-full', data, monitor, cfg, spec, {'fixture': 1}, stop=1)
            resumed = fit(split, 'h2-full', data, monitor, cfg, spec, {'fixture': 1})
            uninterrupted = fit(full, 'h2-full', data, monitor, cfg, spec, {'fixture': 1})
            self.assertEqual(resumed['steps'], uninterrupted['steps'])
            self.assertEqual(resumed['best_epoch'], uninterrupted['best_epoch'])
            self.assertEqual(resumed['best_score'], uninterrupted['best_score'])
            for policy in ('best', 'final'):
                result = [refine_batch(x, base, replay(s, policy, 'cpu'), 'cpu', 2)[0]
                          for s in (resumed, uninterrupted)]
                np.testing.assert_array_equal(*result)
            with self.assertRaises(ValueError):
                fit(split, 'h2-full', data, monitor, cfg, spec, {'fixture': 2})

    def test_isolated_workflow_archive_recovery_and_single_image_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            cache.mkdir()
            meta = cache_fixture(cache)
            out = Path(tmp) / 'run'
            state = plan(cache, out, 'cpu', smoke=True)
            groups = partitions(meta, state['spec'], True)
            contaminated = {**groups, 'fit': np.concatenate((groups['fit'], groups['outer'][:3]))}
            with self.assertRaises(ValueError):
                audit_partitions(meta, contaminated, state['spec'], True)
            fit_expert(cache, out, 'e1')
            fit_expert(cache, out, 'rf')
            prepared = prepare(cache, out)
            for path in ('e1', 'rf'):
                self.assertTrue(set(state['roles']['base']).isdisjoint(prepared['rows']))
            for variant in VARIANTS:
                folder = out / variant
                if variant == 'h2-control':
                    with patch('dmbench.stage5.experiment.write_npz_atomic', side_effect=OSError(122, 'quota')):
                        with self.assertRaises(OSError):
                            run_refinement(cache, out, variant)
                    self.assertFalse((folder / 'forecast').exists())
                    committed = digest(folder / 'latest.pt')
                    run_refinement(cache, out, variant)
                    self.assertEqual(digest(folder / 'latest.pt'), committed)
                else:
                    run_refinement(cache, out, variant)
                checkpoint = torch.load(folder / 'latest.pt', weights_only=True)
                self.assertEqual(checkpoint['identity']['fit_rows'], state['roles']['fit'])
                self.assertEqual(checkpoint['identity']['monitor_rows'], state['roles']['monitor'])
                self.assertTrue(set(state['roles']['outer']).isdisjoint(checkpoint['identity']['fit_rows']))
            dest = Path(tmp) / 'scores'
            self.assertEqual(report(cache, out, dest)['status'], 'smoke_only')
            with (dest / 'summary.csv').open(encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 32)
            self.assertTrue(all('peak_f1' in row and 'radial_change_mae_pp' in row for row in rows))
            self.assertEqual(len(list((dest / 'examples').glob('*.png'))), 18)
            image = np.load(cache / 'maps.npy', mmap_mode='r')[groups['outer'][0], 0]
            predictor = load_predictor(out, 'h2-full')
            predicted = predictor(image)
            condition, target = diffusion_condition(image, predictor)
            np.testing.assert_array_equal(condition, image)
            np.testing.assert_array_equal(target, predicted)
            self.assertEqual(predicted.shape, (3, 100, 100))
            self.assertTrue(np.isfinite(predicted).all() and (predicted > 0).all())
            for bad in (image[None], image[:99], np.zeros_like(image)):
                with self.assertRaises(ValueError):
                    predictor(bad)
            with self.assertRaises(TypeError):
                predictor(image, {'mass': 1})
            with np.load(out / 'h2-full' / 'forecast' / 'predictions.npz') as archived:
                self.assertEqual(archived['best'].dtype, np.float32)
                np.testing.assert_array_equal(archived['row'], state['roles']['outer'])
                np.testing.assert_allclose(archived['best'][0], predicted, rtol=2e-6, atol=1e-6)
            path = out / 'h2-full' / 'forecast' / 'predictions.npz'
            with path.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                load_predictor(out, 'h2-full')


if __name__ == '__main__':
    unittest.main()
