"""Scientific invariants and a synthetic five-fold execution of Stage 3."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from dmbench import benchmark, stage3
from dmbench.architecture_features import ComponentObjective, fit_features, target_components
from dmbench.architectures import FAMILIES, Gaussian, component_names
from dmbench.data import partitions, prepare
from dmbench.geometry import Geometry
from dmbench.io import read_json, write_json
from dmbench.models import input_channels, make_model, paired_d4
from dmbench.neural import load, train
from dmbench.stage3_report import aggregate
from dmbench.transforms import Transform


def fixture(size=16, halos=28):
    n = halos*3
    rng = np.random.default_rng(11)
    geometry = Geometry((size, size))
    x = 1e13*np.exp(-geometry.radius/(3.5+rng.uniform(0, 1, (n, 1, 1)))+rng.normal(0, .05, (n, size, size)))
    correction = -.3*np.exp(-geometry.radius/4)*np.array([.2, .5, 1])[None, :, None, None]
    y = x[:, None]*np.exp(correction+rng.normal(0, .05, (n, 3, size, size)))
    maps = np.concatenate((x[:, None], y), axis=1)
    meta = dict(mask=np.ones((n, 4), bool), redshift=np.repeat([0., .125, .25, .375], n//4),
                match_id=np.repeat(np.arange(halos).astype(str), 3), projection=np.tile(np.arange(3), halos),
                log10_M200_cdm=np.repeat(13+rng.random(halos), 3), image_quantity='synthetic only')
    return maps, meta


class Stage3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_component_targets_telescope_and_preserve_corner_and_annular_rules(self):
        q = np.random.default_rng(7).normal(size=(2, 3, 24, 24)).astype(np.float32)
        geo = Geometry(q.shape[-2:])
        for hybrid in (False, True):
            components = target_components(q, geo, hybrid)
            np.testing.assert_allclose(sum(components), q, atol=5e-7, rtol=0)
            if hybrid:
                np.testing.assert_array_equal(components[0][..., ~geo.disk], 0.)
                for band in components[1:]:
                    np.testing.assert_allclose(geo.profile(band), 0., atol=4e-8, rtol=0)
            rotated = target_components(np.rot90(q, axes=(-2, -1)), geo, hybrid)
            for a, b in zip(components, rotated):
                np.testing.assert_allclose(np.rot90(a, axes=(-2, -1)), b, atol=5e-7, rtol=0)
        for scale in (2, 8):
            result = Gaussian(scale, q.shape[-2:])(torch.from_numpy(q)).numpy()
            np.testing.assert_allclose(result, gaussian_filter(q, (0, 0, scale, scale), mode='reflect'),
                                       rtol=0, atol=3e-7)

    def test_features_are_training_fitted_and_rotate_with_cdm(self):
        maps, raw = fixture()
        geo = Geometry(maps.shape[-2:])
        metadata = dict(redshift=raw['redshift'], mass=raw['log10_M200_cdm'])
        ids = np.arange(9)
        tf = Transform.fit(maps, ids, metadata, ('redshift', 'mass'))
        tf.feature_stats = fit_features(maps, ids, tf, geo)
        before = dict(tf.feature_stats)
        maps[9:] *= 900
        self.assertEqual(fit_features(maps, ids, tf, geo), before)
        md = {k: v[:2] for k, v in metadata.items()}
        images = maps[:2, 0]
        inputs = tf.input(images, geo.radius, md)
        self.assertEqual(inputs.shape[1], 12)
        rotated = tf.input(np.rot90(images, axes=(-2, -1)), geo.radius, md)
        np.testing.assert_allclose(rotated, np.rot90(inputs, axes=(-2, -1)), atol=1e-5, rtol=1e-5)
        x, y = paired_d4(torch.from_numpy(inputs), torch.from_numpy(maps[:2, 1:].astype(np.float32)), [1, 1])
        torch.testing.assert_close(x, torch.from_numpy(rotated), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y, torch.from_numpy(np.rot90(maps[:2, 1:].astype(np.float32),
                                                              axes=(-2, -1)).copy()))

    def test_constrained_heads_and_positive_decode_under_bf16(self):
        geo = Geometry((24, 24))
        for family in FAMILIES:
            derived = family in ('residual_features', 'residual_hybrid')
            cfg = dict(radius_input=True, stage3_shape=[24, 24], stage3_widths=[4, 8, 12], radial_bin_width=2,
                       stage3_features=derived, condition_mass=derived, condition_redshift=derived)
            net = make_model(family, cfg)
            x = torch.rand(2, input_channels(cfg), 24, 24)
            names = component_names(family)
            if names:
                with torch.no_grad():
                    net.fine_head.weight.normal_(std=.1)
                    net.coarse_head.weight.normal_(std=.1)
                    net.mid_head.weight.normal_(std=.1)
                    if net.hybrid:
                        net.radial_net[-1].weight.normal_(std=.1)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                q, parts = net.outputs(x)
                if parts:
                    torch.testing.assert_close(q, sum(parts))
                reconstructed = x[:, :1].float().add(1)*torch.exp(q.float())
                self.assertTrue(torch.isfinite(reconstructed).all() and (reconstructed > 0).all())
                reconstructed.mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            if net.hybrid:
                self.assertTrue(np.all(parts[0].detach().numpy()[..., ~geo.disk] == 0.))
                for band in parts[1:]:
                    np.testing.assert_allclose(geo.profile(band.detach().numpy()), 0., rtol=0, atol=2e-7)

    def test_rms_and_resumed_component_training(self):
        maps, raw = fixture()
        geo = Geometry(maps.shape[-2:])
        meta = dict(row=np.arange(len(maps)), halo=raw['match_id'], redshift=raw['redshift'],
                    mass=raw['log10_M200_cdm'])
        tr, va = np.arange(12), np.arange(12, 18)
        tf = Transform.fit(maps, tr)
        q = tf.target(maps[tr, 0], maps[tr, 1:], 'log_ratio')
        aux = ComponentObjective(('coarse', 'mid', 'fine'), geo)
        for chunk in np.array_split(q, 3):
            aux.prepare(chunk)
        aux.to('cpu')
        np.testing.assert_allclose(aux.rms, [np.sqrt((a.astype(float)**2).mean((0, 2, 3))) for a in target_components(q, geo)])
        cfg = read_json(stage3.ROOT/'configs/all_redshifts_rot4_logratio.json')
        cfg.update(device='cpu', threads=1, max_epochs=2, batch_size=8, max_batches_per_epoch=2,
                   stage3_shape=list(geo.radius.shape), stage3_widths=[4, 8, 12], stage3_component_weight=.25)
        with tempfile.TemporaryDirectory() as work:
            a, b = (Path(work)/name for name in ('direct', 'resumed'))
            train(maps, meta, tr, va, geo, cfg, 'residual_scales', 'log_ratio', 433, a, resumable=True)
            train(maps, meta, tr, va, geo, cfg, 'residual_scales', 'log_ratio', 433, b, stop_epoch=1, resumable=True)
            train(maps, meta, tr, va, geo, cfg, 'residual_scales', 'log_ratio', 433, b, resumable=True)
            aa, bb = (torch.load(path/'latest.pt', weights_only=True) for path in (a, b))
            for key in aa['weights']:
                torch.testing.assert_close(aa['weights'][key], bb['weights'][key], rtol=0, atol=0)

    def test_synthetic_five_fold_aggregates_and_reuses_exact_cohort(self):
        maps, raw = fixture()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src = root/'source'
            src.write_bytes(b'synthetic stage3')
            cache, out, base = root/'cache', root/'stage3', root/'baseline'
            with patch('dmbench.data.load_source', return_value=(raw, maps)):
                _, meta, _ = prepare(src, cache, 'all')
            spec = read_json(stage3.DEFAULT_MATRIX)
            spec.update(widths=[4, 8, 12], baseline_matrix='base_spec.json', correction_metrics_every=1)
            base_config = read_json(stage3.ROOT/'configs/all_redshifts_rot4_logratio.json')
            base_config.update(unet_widths=[4, 8, 12], cnn_width=4, rf_trees=2, rf_jobs=1, rf_pixels_per_map=8,
                               threads=1, max_batches_per_epoch=1)
            write_json(root/'base.json', base_config)
            write_json(root/'base_spec.json', dict(base_config='base.json', seed=433, epochs=1,
                                                   neural=[dict(name='reference', family='unet')]))
            write_json(root/'stage3_spec.json', spec)
            run = stage3.plan(cache, out, root/'stage3_spec.json', device='cpu')
            self.assertEqual(len(run['jobs']), 20)
            self.assertRaisesRegex(ValueError, 'Complete the 20', aggregate, cache, out)
            for job in run['jobs']:
                done = stage3.run_job(cache, out, job['id'])
                _, va = partitions(meta, job['fold'])
                self.assertEqual(done['validation_rows'], meta['row'][va].tolist())
            self.assertEqual(stage3.pending(cache, out), [])
            job = run['jobs'][3]
            net, tf, _ = load(benchmark.folder_for(out, job)/'training/checkpoint.pt')
            self.assertTrue(net.hybrid)
            self.assertIn('mean', tf.feature_stats)

            state = benchmark.plan(cache, base, root/'base_spec.json', device='cpu')
            for job in state['jobs']:
                benchmark.run_job(cache, base, job['id'])
            # Plot routines have independent shape checks through the smoke CLI.
            final = aggregate(cache, out, base)
            self.assertEqual(aggregate(cache, out, base), final)
            with (final/'summary.csv').open(encoding='utf-8-sig') as stream:
                records = list(csv.DictReader(stream))
            self.assertIn('gaussian', {r['model'] for r in records})
            self.assertIn('head_radial_log_mae', {r['metric'] for r in records})
            self.assertIn('mass_group', {r['stratum'] for r in records})
            self.assertIn(read_json(final/'decision.json')['status'],
                          ('candidate_identified', 'no_architecture_met_review_targets'))
            self.assertFalse(read_json(final/'provenance.json')['heldout_scored'])
            stage3.evaluate_tta(cache, out, 'e3', root/'tta')
            self.assertTrue((root/'tta/paired.csv').is_file())
