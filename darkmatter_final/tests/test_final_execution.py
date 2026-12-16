"""Synthetic authorization and artifact tests for the final held-out workflow."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os
import pickle
import shutil

import numpy as np

from darkmatter_final.artifacts.provenance import publication, verify_output
from darkmatter_final.config import BENCHMARK
from darkmatter_final.data.dataset import Dataset, prepare_data
from darkmatter_final.data.geometry import Geometry
from darkmatter_final.data.heldout import _native_density, heldout_metadata
from darkmatter_final.experiments import final_cli, heldout, rf_numerical
from darkmatter_final.experiments.analytical import fit_candidate, compare_scores, verify_member
from darkmatter_final.experiments.benchmark import _score, _predictions, cross_validate
from darkmatter_final.experiments.model_artifacts import PARITY, density_digest, expected_roles, rf_parity
from darkmatter_final.experiments.selection import ADDITIVE, active, select
from darkmatter_final.io import SIGMAS, digest, fingerprint, read_json, write_json, write_npz_atomic
from darkmatter_final.models import MODELS, NEURAL
from darkmatter_final.models.simple_logratio import MODEL, fit_parameters, log_ratio, predict
from darkmatter_final.training.classical import forecast_classical
from darkmatter_final.training.workflow import configuration, open_fit
from darkmatter_final.tests.test_standalone import fixture


class CandidateTests(TestCase):
    def test_variable_projection_recovers_known_profiles(self):
        geom=Geometry()
        pars=dict(A=.6,B=.04,C=.03,R=8.,p=.74,q=0.)
        exact=log_ratio(geom.centers,pars)
        fitted,report=fit_parameters(geom.centers,np.repeat(exact[None],12,axis=0))
        self.assertEqual(len(report['starts']),9)
        np.testing.assert_allclose(log_ratio(geom.centers,fitted),exact,rtol=0,atol=2e-7)
        x=np.arange(10000,dtype=float).reshape(1,100,100)+1
        p=predict(x,pars,geom)
        np.testing.assert_array_equal(p[...,~geom.disk],np.broadcast_to(x[:,None],p.shape)[...,~geom.disk])
        np.testing.assert_allclose(geom.profile(p),geom.profile(x)[:,None]*10**exact,rtol=2e-14,atol=0)
        self.assertGreater(p.min(),0)
        for bad in (dict(pars,q=.2),dict(pars,R=float('nan'))):
            with self.assertRaises(ValueError):
                predict(x,bad,geom)

    def test_five_member_linear_mean_and_bad_inputs(self):
        shape=(3,3,100,100)
        arrays=[np.full(shape,value) for value in (1.,3.,7.,11.,13.)]
        mean,hashes=heldout.linear_average(arrays,shape,5)
        self.assertEqual(len(hashes),5)
        np.testing.assert_array_equal(mean,7.)
        for values in (arrays[:4], arrays[:4]+[np.zeros(shape)],arrays[:4]+[np.full(shape,np.nan)]):
            with self.assertRaises(ValueError):
                heldout.linear_average(values,shape,5)


class SyntheticHeldout(TestCase):
    def test_end_to_end_both_analytical_choices(self):
        from darkmatter_final.analysis.final_publication import publish_heldout
        with TemporaryDirectory() as temp:
            root=Path(temp)
            raw,split=fixture(root)
            with raw.open('rb') as file:
                metadata,maps=pickle.load(file)
            with np.load(split,allow_pickle=False) as m:
                locked=m['fold']==-1
            maps[locked,1:]=maps[locked,:1]*np.array([.99,.97,.95])[None,:,None,None]
            raw.write_bytes(pickle.dumps((metadata,maps),protocol=4))
            prepare_data(raw,split,root/'cache',smoke=True)
            source=Dataset(root/'cache')

            original=os.pread
            requests=[]
            def tracked(fd,size,offset):
                requests.append((size,offset))
                return original(fd,size,offset)
            with patch('darkmatter_final.data.heldout.os.pread',side_effect=tracked):
                density=_native_density(raw,heldout_metadata(split,True))
            self.assertEqual(density.shape,(9,1,100,100))
            self.assertEqual(len(requests),9)
            self.assertTrue(all(n==80000 for n,_ in requests))
            np.testing.assert_array_equal(density[:,0],maps[locked,0])

            cv=root/'cv'
            cross_validate(source,cv,tuple(MODELS),tuple(range(5)),'cpu')
            benchmark=cv/'scores/all'
            fits=cv/'fits'
            proof=verify_output(benchmark)
            use=root/'fixture-reference'
            # The fixture benchmark carries the same scoring inventory as the archived reference.
            shutil.copytree(benchmark,use)
            bundle=root/'bundle'
            reference_root=root/'rf-references'
            reference_root.mkdir()
            binding=dict(operation='heldout-member-bundle',smoke=True,parity=PARITY,
                         cohort_sha256=digest(split),cache_sha256=digest(source.path/'completion.json'))
            with publication(bundle,binding) as tmp:
                members={n:{} for n in ('rf',ADDITIVE,*NEURAL)}
                for fold in range(5):
                    for name in members:
                        config=configuration(name,True)
                        record=dict(rows=expected_roles(source,name,fold),config_sha256=fingerprint(config))
                        if name=='rf':
                            prediction=dict(_predictions(source,cv/'predictions',fold,('rf',)))['rf']
                            ref=reference_root/f'fold{fold}.npz'
                            np.savez(ref,row=record['rows']['outer'],channels=SIGMAS,random_forest=prediction)
                            record.update(decoded_sha256=density_digest(prediction),archive=dict(
                                root='benchmark_v1',relative_path=ref.name,bytes=ref.stat().st_size,sha256=digest(ref)))
                        else:
                            fit=fits/name/f'fold{fold}'
                            _,chosen,path=open_fit(source,name,fold,fit)
                            out=tmp/name/f'fold{fold}'
                            out.mkdir(parents=True)
                            dest=out/('model.json' if name==ADDITIVE else 'checkpoint.pt')
                            shutil.copyfile(path,dest)
                            record.update(checkpoint_sha256=digest(dest))
                            if name in NEURAL:
                                shutil.copyfile(fit/'statistics.json',out/'statistics.json')
                                record.update(epoch=chosen['epoch'],statistics_sha256=digest(out/'statistics.json'))
                        members[name][str(fold)]=record
                write_json(tmp/'members.json',dict(**binding,members=members))
            rf_root=root/'rf-recovery'
            shutil.copytree(fits/'rf',rf_root/'fits')
            for fold in range(5):
                rf_parity(source,bundle,fold,rf_root/'fits'/f'fold{fold}',rf_root/'parity'/f'fold{fold}')
            numerical_approval=root/'numerical-approval'
            with self.assertRaisesRegex(ValueError,'Explicit author'):
                rf_numerical.authorize(source,bundle,rf_root,numerical_approval,'','Roundoff',rf_numerical.CONFIRMATION)
            with self.assertRaises(FileNotFoundError):
                rf_numerical.parity(source,bundle,rf_root,0,numerical_approval,reference_root,root/'missing-approval')
            rf_numerical.authorize(source,bundle,rf_root,numerical_approval,'Synthetic author',
                                   'Test rounding equivalence on the development fixture',rf_numerical.CONFIRMATION)
            with patch.object(rf_numerical,'forecast_classical',side_effect=lambda *args:forecast_classical(*args)*1.001):
                with self.assertRaisesRegex(ValueError,'numerical parity failed fold 0'):
                    rf_numerical.parity(source,bundle,rf_root,0,numerical_approval,reference_root,root/'material-error')
            with patch.object(rf_numerical,'forecast_classical',side_effect=lambda *args:np.nextafter(forecast_classical(*args),np.inf)):
                for fold in range(5):
                    accepted=rf_numerical.parity(source,bundle,rf_root,fold,numerical_approval,reference_root,
                                                 rf_root/'parity-numerical'/f'fold{fold}')
                    self.assertTrue(accepted['passed'])
                    self.assertFalse(accepted['bitwise_equal'])

            investigation=root/'analytical'
            for fold in range(5):
                fit_candidate(source,investigation/'members'/f'fold{fold}',fold)
            receipts=[digest(investigation/'members'/f'fold{k}'/'completion.json') for k in range(5)]
            with publication(investigation/'metrics',dict(operation='candidate-metrics',smoke=True)) as folder:
                _score(source,(MODEL,),tuple(range(5)),
                       lambda fold,cdm:[(MODEL,verify_member(source,investigation/'members'/f'fold{fold}',fold)[1])],
                       BENCHMARK,folder,{})
            record=dict(operation='six-model-comparison',smoke=True,benchmark_sha256=digest(use/'completion.json'),
                        cache_sha256=binding['cache_sha256'],members=receipts,
                        metrics_sha256=digest(investigation/'metrics/completion.json'))
            with publication(investigation/'comparison',record) as tmp:
                compare_scores(source,use,investigation/'metrics',tmp)

            for model in (ADDITIVE,MODEL):
                with self.subTest(analytical=model):
                    work=root/model
                    select(source,use,investigation,bundle,work,ADDITIVE,'Synthetic author',synthetic=True)
                    pending=heldout.prepare_manifest(source,bundle,root/'missing-rf',work,root/(model+'-pending'))
                    self.assertEqual(pending['readiness'],'pending')
                    with self.assertRaisesRegex(ValueError,'lacks the five RF'):
                        heldout.verify_manifest(root/(model+'-pending'),split)
                    if model==MODEL:
                        select(source,use,investigation,bundle,work,MODEL,'Synthetic author',synthetic=True)
                        with self.assertRaisesRegex(ValueError,'outdated'):
                            heldout.verify_manifest(root/(model+'-pending'),split,require_ready=False)
                    manifest=work/'manifest'
                    approval_path=numerical_approval if model==MODEL else None
                    self.assertEqual(heldout.prepare_manifest(source,bundle,rf_root,work,manifest,
                                                             rf_numerical_authorization=approval_path)['readiness'],'ready')
                    if approval_path:
                        cohort=read_json(manifest/'rf-cohort-parity.json')
                        self.assertEqual(cohort['n_projections'],int(np.count_nonzero(source.meta['fold']>=0)))
                        self.assertEqual(set(cohort['metrics']),set(rf_numerical.METRICS))
                        evidence=rf_root/'parity-numerical/fold4/scores.npz'
                        original=evidence.read_bytes()
                        evidence.write_bytes(original+b'corrupted')
                        with self.assertRaisesRegex(ValueError,'inventory or SHA-256'):
                            heldout.verify_manifest(manifest,split)
                        evidence.write_bytes(original)
                        self.assertEqual(heldout.verify_manifest(manifest,split)['readiness'],'ready')
                    cdm=work/'cdm'
                    heldout.extract(manifest,split,raw,cdm,None)
                    cdmbad=work/'wrong-rows'
                    with np.load(cdm/'cdm.npz',allow_pickle=False) as fp:
                        archive={k:fp[k] for k in fp.files}
                    archive['row']=archive['row'][::-1]
                    with publication(cdmbad,verify_output(cdm)['identity'],scope='internal_heldout_cdm') as bad:
                        write_npz_atomic(bad/'cdm.npz',**archive)
                    with self.assertRaisesRegex(ValueError,'row identities'):
                        heldout.infer(manifest,split,cdmbad,work/'rejected','cpu')
                    predictions=work/'predictions'
                    hidden=root/'temporarily-hidden-raw.pkl'
                    raw.rename(hidden)
                    try:
                        parser=ArgumentParser()
                        final_cli.add_commands(parser.add_subparsers(dest='command',required=True))
                        final_cli.run(parser.parse_args([
                            'infer-heldout','--manifest',str(manifest),'--split',str(split),
                            '--cdm',str(cdm),'--out',str(predictions),'--device','cpu',
                        ]))
                    finally:
                        hidden.rename(raw)
                    bad_path=work/'wrong-channel-forecasts'
                    with publication(bad_path,verify_output(predictions)['identity'],
                                     scope='internal_heldout_predictions') as bad:
                        for item in sorted(predictions.iterdir()):
                            if item.name not in ('completion.json',f'{model}.npz'):
                                shutil.copyfile(item,bad/item.name)
                        with np.load(predictions/f'{model}.npz',allow_pickle=False) as fp:
                            archive={k:fp[k] for k in fp.files}
                        archive['channels']=archive['channels'][::-1]
                        write_npz_atomic(bad/f'{model}.npz',**archive)
                    with self.assertRaisesRegex(ValueError,'channel'):
                        heldout.freeze(manifest,split,cdm,bad_path,work/'rejected-freeze')
                    frozen=work/'predictions-frozen'
                    heldout.freeze(manifest,split,cdm,predictions,frozen)
                    with self.assertRaisesRegex(ValueError,'locked'):
                        select(source,use,investigation,bundle,work,ADDITIVE,'Synthetic author',synthetic=True)
                    with patch('darkmatter_final.experiments.heldout._native_density') as target:
                        with self.assertRaises(FileNotFoundError):
                            heldout.score(manifest,split,cdm,predictions,frozen,work/'missing',raw,work/'score')
                        target.assert_not_called()
                    auth=work/'approval'
                    heldout.authorize(frozen,auth,'Synthetic author','score-frozen-internal-holdout')
                    scored=work/'score'
                    heldout.score(manifest,split,cdm,predictions,frozen,auth,raw,scored)
                    self.assertFalse((scored/'per_fold.csv').exists())
                    self.assertTrue((scored/'supplementary.csv').is_file())
                    self.assertEqual(read_json(scored/'provenance.json')['n_projections'],9)
                    with self.assertRaises(ValueError):
                        publish_heldout(scored,work/'paper-formal')
                    publish_heldout(scored,work/'paper',synthetic=True)
                    self.assertTrue((work/'paper/heldout/main/figure2_spatial_reconstruction.pdf').is_file())
                    # A post-freeze payload mutation cannot be replayed or scored.
                    target=predictions/f'{model}.npz'
                    with target.open('ab') as file:
                        file.write(b'altered')
                    with self.assertRaisesRegex(ValueError,'inventory or SHA'):
                        heldout.freeze(manifest,split,cdm,predictions,frozen)
                    self.assertIn(model,active(work)[1]['models'])
            self.assertEqual(verify_output(benchmark),proof)
