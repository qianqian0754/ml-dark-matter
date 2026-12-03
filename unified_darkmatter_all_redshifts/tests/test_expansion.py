"""Regression checks for snapshot identities and exhaustive rotation views."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from dmbench.data import prepare,partitions,training_views,augmentation_mode
from dmbench.classical import fit_forest
from dmbench.geometry import Geometry
from dmbench.io import read_json

ROOT=Path(__file__).resolve().parents[1]

class ExpansionTests(unittest.TestCase):
    def test_rot4_has_exactly_four_views_per_training_map(self):
        rows,codes=training_views(7,{'augmentation':'rot4','augment_d4':True})
        self.assertEqual(len(rows),28)
        for i in range(7):
            self.assertEqual(codes[rows==i].tolist(),[0,1,2,3])
        self.assertEqual(augmentation_mode({'augment_d4':True}),'random_d4')
        with self.assertRaises(ValueError): augmentation_mode({'augmentation':'bad'})

    def test_duplicate_ids_across_redshift_and_unexpanded_partitions(self):
        n=12*3
        meta=dict(mask=np.ones((2*n,4),bool),redshift=np.repeat([0.,.125],n),
                  match_id=np.tile(np.repeat([f'h{i}' for i in range(12)],3),2),
                  projection=np.tile([0,1,2],24),
                  log10_M200_cdm=np.r_[np.repeat(np.arange(12)+13.,3),np.repeat(np.arange(12)+13.1,3)])
        maps=np.ones((2*n,4,4,4))
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source'; source.write_bytes(b'test')
            with patch('dmbench.data.load_source',return_value=(meta,maps)):
                _,m,s=prepare(source,Path(temp)/'all','all')
                self.assertEqual(s['n_halos'],24)
                self.assertEqual(s['n_projections'],72)
                tr,va=partitions(m,0)
                self.assertFalse(set(m['halo'][tr]) & set(m['halo'][va]))
                self.assertEqual(len(training_views(len(tr),{'augmentation':'rot4'})[0]),len(tr)*4)
                self.assertEqual(len(m['row']),72)
                _,_,again=prepare(source,Path(temp)/'all','all')
                self.assertEqual(s,again)
                with self.assertRaisesRegex(ValueError,'different source/protocol'):
                    prepare(source,Path(temp)/'all',0.)
                _,_,single=prepare(source,Path(temp)/'single',0.)
                self.assertEqual(single['n_halos'],12)

    def test_forest_samples_each_rotation_and_uses_three_targets(self):
        rng=np.random.default_rng(1)
        x=np.exp(rng.normal(2,.2,(2,100,100)))
        maps=np.concatenate((x[:,None],x[:,None]*np.array([.8,.9,1.1])[None,:,None,None]),1)
        config=read_json(ROOT/'configs'/'formal.json')
        config.update(augmentation='rot4',rf_trees=2,rf_max_depth=2,rf_pixels_per_map=8,rf_jobs=1)
        model,_,details=fit_forest(maps,np.arange(2),Geometry(),config,'log_ratio',433)
        self.assertEqual(details['sampled_pixels'],2*4*8)
        self.assertEqual(details['training_views'],8)
        self.assertEqual(model.n_outputs_,3)

if __name__=='__main__': unittest.main()
