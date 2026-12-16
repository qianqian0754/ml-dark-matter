"""Development-only equivalence and publication regressions."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from darkmatter_final.artifacts import Development, Inputs, csv_records, publication, verify_output
from darkmatter_final.data import verify_cache
from darkmatter_final.evaluation import SUMMARY_TABLES, chosen_examples
from darkmatter_final.models import CONFIG, MODELS, analytical_predict, neural_predict, random_forest_predict
from darkmatter_final.run import parser

from dmbench.classical import classical_predict, forest_predict, pixel_features
from dmbench.final_benchmark.evaluate import COLUMNS
from dmbench.final_benchmark.metrics import ADJACENT, Evaluation, METRICS, SPATIAL, reduce_halos
from dmbench.geometry import Geometry
from dmbench.io import digest
from dmbench.neural import project_positive
from dmbench.stage6.final_cv.workflow import checkpoint
from dmbench.stage6.padt.physics import Objectives, Reconstruction, empirical_prior
from dmbench.stage6.padt.protocol import fit_statistics
from dmbench.stage6.padt_v2.train import forecast, model_for
from dmbench.transforms import Transform


class UnitTests(unittest.TestCase):
    def test_strict_registry_and_cli(self):
        self.assertEqual(tuple(MODELS), ('identity','simple_function','rf','matched-unet','padt-radial'))
        self.assertEqual(parser().parse_args(['fit','--model','rf','--fold','4','--out','f']).fold,4)
        for command in ('verify-data','inspect','benchmark','padt-ablation','figures','report'):
            self.assertEqual(parser().parse_args([command]).command,command)

    def test_publish_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'artifact'
            with publication(out, {'source':'fixture'}) as stage:
                (stage/'data').write_text('frozen')
            with publication(out, {'source':'fixture'}) as stage:
                self.assertIsNone(stage)
            with self.assertRaises(ValueError):
                with publication(out, {'source':'other'}):
                    pass
            (out/'data').write_text('changed')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                verify_output(out)
            with self.assertRaises(ValueError):
                with publication(Path(directory)/'incomplete', {}):
                    raise ValueError('failed')
            self.assertFalse((Path(directory)/'incomplete').exists())

    def test_mass_quantiles_are_deterministic_and_use_complete_triplets(self):
        halos = np.repeat(['a','b','c','d','e'],3)
        views = np.tile([0,1,2],5)
        x = np.broadcast_to(np.repeat([5.,1.,3.,4.,2.],3)[:,None,None],(15,100,100))
        args=(x, halos, views, np.arange(15), 2)
        cases = chosen_examples(*args)
        self.assertEqual([(c['mass_category'],c['halo'],c['projection']) for c in cases],
                         [('low','b',0),('median','c',0),('high','a',0)])
        permutation = np.random.default_rng(433).permutation(15)
        shuffled = chosen_examples(*(a[permutation] for a in args[:-1]),2)
        self.assertEqual([c['row'] for c in shuffled], [c['row'] for c in cases])


class FormalDevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        argv = ['benchmark']
        if 'DM_FINAL_TEST_RESULTS' in os.environ:
            argv[:0] = ['--results',os.environ['DM_FINAL_TEST_RESULTS']]
        cls.args = parser().parse_args(argv)
        if not (cls.args.reference/'completion.json').is_file():
            raise unittest.SkipTest('Verified local development reference is unavailable')
        torch.set_num_threads(4)
        cls.dev = Development(Inputs.locate(cls.args))
        cls.audit = cls.dev.audit

    def test_group_roles_and_cache_guard(self):
        maps, meta, indices = verify_cache(self.dev.inputs.cache)
        self.assertEqual(len(indices),2502)
        self.assertEqual(len(set(meta['halo'][indices])),834)
        for fold, groups in enumerate(self.audit.groups):
            for role,pos in groups.items():
                np.testing.assert_array_equal(meta['row'][pos],self.audit.state['folds'][fold][role])
                self.assertTrue((meta['fold'][pos]>=0).all())
            self.assertFalse(np.intersect1d(groups['fit'],groups['outer']).size)
        with self.assertRaisesRegex(ValueError,'Only explicit development'):
            maps[np.flatnonzero(meta['fold']<0)[:1],0]

    def test_fit_statistics_prior_features_and_normalization(self):
        root, state, groups, (saved, sha, norm) = self.dev.training_state(0)
        self.assertEqual(sha, digest(root/'statistics/fit.json'))
        self.assertEqual(saved, json.loads((root/'statistics/fit.json').read_text()))
        self.assertEqual(norm, json.loads((root/'statistics/loss_normalization.json').read_text())['scales'])
        fresh = fit_statistics(self.audit.source, groups['fit'],state['config'])
        for key in ('prior','log_mean','log_std'):
            np.testing.assert_allclose(fresh[key],saved[key],rtol=2e-13,atol=0.)
        # Torch float32 feature and raw loss reductions may round differently on ARM.
        for key in ('feature_mean','feature_std','loss_reference'):
            np.testing.assert_allclose(fresh[key],saved[key],rtol=3e-5,atol=3e-7)
        x = torch.from_numpy(self.audit.source.maps[groups['outer'][:2],0].astype(np.float32))[:,None]
        model = model_for('padt-radial',state['config'],saved,'cpu')
        actual = model.annular.features(x)
        torch.testing.assert_close(actual, Reconstruction().features(x),rtol=0,atol=0)
        self.assertEqual(tuple(actual.shape),(2,104))
        np.testing.assert_array_equal(fresh['prior'],empirical_prior(
            self.audit.source.maps,self.audit.meta,groups['fit'],self.audit.source.geometry))

    def test_exact_neural_forward_and_active_losses(self):
        source = self.audit.source
        geometry = source.geometry
        for fold in (0,4):
            root,state,groups,(stats,_,_) = self.dev.training_state(fold)
            maps = source.maps[groups['outer'][:3]]
            for name,count in (('matched-unet',118163),('padt-radial',145617)):
                weights, entry = checkpoint(root,state,name,'final')
                self.assertEqual(entry['epoch'],30)
                model = model_for(name,state['config'],stats,'cpu')
                model.load_state_dict(weights,strict=True)
                self.assertEqual(sum(p.numel() for p in model.parameters()),count)
                expected, _, _ = forecast(model,maps[:,0],'cpu',state['config']['batch_size'])
                actual = neural_predict(name,state['config'],stats,weights,maps[:,0],'cpu')
                np.testing.assert_array_equal(actual,expected)
                x,y,p = map(torch.from_numpy,(maps[:,:1].astype('float32'),maps[:,1:].astype('float32'),actual))
                losses = Objectives(Reconstruction(),state['config']['sigma'])(x,y,p)
                self.assertEqual(float(losses[0]),float((p.log10()-y.log10()).abs().mean()))
                direct = np.square(geometry.profile(actual-y.numpy())/geometry.profile(x.numpy())).mean()
                np.testing.assert_allclose(float(losses[1]),direct,rtol=2e-6,atol=1e-9)
        self.assertEqual(self.audit.state['effective']['padt-radial'],[1.0,.1,0,0,0])

    def test_analytical_and_archived_rf_evaluation(self):
        fold, audit = 0, self.audit
        rows = audit.groups[fold]['outer']
        maps = audit.source.maps[rows]
        geometry = audit.source.geometry
        cdms = maps[:,0]
        simple, entry = self.dev.simple(fold,cdms)
        expected = project_positive(cdms,classical_predict(entry['parameters'],cdms,geometry),1e-6)[0]
        np.testing.assert_allclose(simple,expected,rtol=2e-13,atol=0.)
        expected_id = np.broadcast_to(cdms[:3,None],(3,3,100,100))
        np.testing.assert_array_equal(analytical_predict({'family':'identity'},cdms[:3],geometry,1e-6),expected_id)
        stream = audit.predictions(fold)
        try:
            p = next(prediction for name,prediction in stream if name == 'rf')[:3]
        finally:
            stream.close()
        self.assertEqual(audit.summary['folds'][-1]['models']['rf'],self.dev.audit_reference['folds'][0]['models']['rf'])
        measure = Evaluation(cdms[:3],maps[:3,1:],geometry,self.dev.spec['gaussian'])
        overall,cross,_,_ = measure.compare(p)
        values = np.concatenate((overall,cross.reshape(3,-1)),axis=1)
        records = {int(r['row']):r for r in csv_records(self.dev.inputs.reference/'per_projection.csv') if r['model']=='rf'}
        expected = [[float(records[meta_row][key]) for key in COLUMNS] for meta_row in audit.meta['row'][rows[:3]]]
        np.testing.assert_array_equal(values,np.array(expected))

    def test_rf_feature_and_decode_interface(self):
        x = self.audit.source.maps[self.audit.groups[0]['outer'][:1],0]
        transform = Transform(14.1,.51,1.,[1,1,1])
        geometry = Geometry()
        seen = []

        class CalibratedFixture:
            def predict(self, features):
                seen.append(features.copy())
                return np.stack((.2*features[:,0],.1*features[:,1],.05*features[:,2]),axis=1)

        forest = CalibratedFixture()
        actual = random_forest_predict(forest,transform,x,geometry,1e-6)
        orig = project_positive(x,forest_predict(forest,x,transform,'log_ratio',geometry),1e-6)[0]
        np.testing.assert_array_equal(actual,orig)
        np.testing.assert_array_equal(seen[0],seen[1])
        np.testing.assert_array_equal(seen[0],pixel_features(x[0],transform,geometry))

    def test_complete_tables_and_projection_to_halo_pooling(self):
        root = self.args.results/'benchmark'
        if not root.is_dir():
            self.skipTest('Five-model publication is unavailable')
        verify_output(root)
        per_halo = csv_records(root/'per_halo.csv')
        projection = csv_records(root/'per_projection.csv')
        self.assertEqual(len(projection),5*2502)
        self.assertEqual(len(per_halo),5*834)
        for name in MODELS:
            rows=[r for r in projection if r['model']==name]
            key, vals = reduce_halos([[float(r[k]) for k in COLUMNS] for r in rows],
                                    np.array([r['halo'] for r in rows]),np.array([int(r['projection']) for r in rows]))
            pooled = sorted((r for r in per_halo if r['model']==name),key=lambda r:r['halo'])
            self.assertEqual(key.tolist(),[r['halo'] for r in pooled])
            np.testing.assert_array_equal(vals,[[float(r[k]) for k in COLUMNS] for r in pooled])
        for file in ('overall_benchmark','per_cross_section','per_redshift','per_fold','per_halo','per_projection'):
            old, new = (csv_records(path/f'{file}.csv') for path in (self.dev.inputs.reference,root))
            if file in SUMMARY_TABLES:
                old = [{k:v for k,v in row.items() if k not in ADJACENT} for row in old]
            for name in set(MODELS)-{'simple_function'}:
                self.assertEqual([r for r in old if r['model']==name],[r for r in new if r['model']==name])
        slices = csv_records(root/'per_cross_section.csv')
        self.assertEqual(len(slices),15)
        self.assertTrue(all(set(SPATIAL)<=set(r) and METRICS[-1] not in r for r in slices))
        provenance = json.loads((root/'provenance.json').read_text())
        self.assertEqual(provenance['development_density_sha256'],CONFIG['development_density_sha256'])
        self.assertFalse(provenance['training'] or provenance['heldout_scored'])


if __name__ == '__main__':
    unittest.main()
