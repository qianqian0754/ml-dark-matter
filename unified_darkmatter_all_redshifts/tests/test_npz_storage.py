import errno
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from dmbench.io import digest, read_json, write_json
from dmbench.npz_storage import (accept_storage_revision, checked_plan, member_digest, members, optimize_archive,
                                 plan_fingerprint, same_array_bytes, storage_revision, write_npz_atomic)
from dmbench.stage4 import Job, ROOT, run_job


class NPZStorageTests(unittest.TestCase):
    def test_dry_run_and_repack_keep_exact_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/'predictions.npz'
            # Compare bytes, including non-native byte order, signed zero and a NaN payload.
            numeric = np.array([0, 0x8000000000000000, 0x7ff800000000002a], dtype='>u8').view('>f8')
            target = np.asfortranarray(np.tile(numeric[:, None], (1, 20000)))
            np.savez(archive, row=np.arange(3, dtype=np.int64), prediction=target,
                     label=np.array(['x', 'y', 'z']))
            old_hash = digest(archive)
            with zipfile.ZipFile(archive) as before:
                member_hashes = {item.filename: member_digest(before, item) for item in members(before)}
            estimate = optimize_archive(archive)
            self.assertGreater(estimate['estimated_saved_bytes'], 0)
            self.assertEqual(estimate['actual_saved_bytes'], 0)
            self.assertEqual(old_hash, digest(archive))
            self.assertEqual(list(Path(tmp).iterdir()), [archive])
            result = optimize_archive(archive, apply=True)
            self.assertEqual(result['before_sha256'], old_hash)
            self.assertEqual(result['after_sha256'], digest(archive))
            self.assertGreater(result['actual_saved_bytes'], 0)
            with zipfile.ZipFile(archive) as after:
                self.assertTrue(all(item.compress_type == zipfile.ZIP_DEFLATED for item in members(after)))
                self.assertEqual(member_hashes, {item.filename: member_digest(after, item) for item in members(after)})
            with np.load(archive, allow_pickle=False) as zipped:
                self.assertEqual(zipped.files, ['row', 'prediction', 'label'])
                self.assertTrue(same_array_bytes(zipped['prediction'], target))
            self.assertEqual(optimize_archive(archive, apply=True)['status'], 'already_compressed')

    def test_disk_quota_or_failed_verification_leaves_old_archive_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/'predictions.npz'
            np.savez(archive, row=np.arange(4), prediction=np.zeros(10000))
            original = archive.read_bytes()
            for target, error in [('flush_archive', OSError(errno.EDQUOT, 'Disk quota exceeded')),
                                  ('member_digest', ValueError('Invalid compressed member'))]:
                with self.subTest(operation=target), patch(f'dmbench.npz_storage.{target}', side_effect=error):
                    with self.assertRaises(type(error)):
                        optimize_archive(archive, apply=True)
                self.assertEqual(archive.read_bytes(), original)
                self.assertEqual(list(Path(tmp).iterdir()), [archive])
            with patch('dmbench.npz_storage.same_array_bytes', return_value=False):
                with self.assertRaisesRegex(ValueError, 'verification failed'):
                    write_npz_atomic(archive, row=np.arange(9))
            self.assertEqual(archive.read_bytes(), original)
            self.assertEqual(list(Path(tmp).iterdir()), [archive])

    def test_frozen_revision_accepts_only_exact_patch_and_explicit_receipt(self):
        current = {p.name: digest(p) for p in (ROOT/'dmbench').glob('*.py')}
        manifest = read_json(ROOT/'configs/stage4_storage_v1.json')
        state = dict(code_hashes=(current | manifest['before']), protocol_id=manifest['protocol_id'])
        state['code_hashes'].pop('npz_storage.py')
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'explicit authorization'):
                accept_storage_revision(run, state, current)
            write_json(run/'storage_revision.json', manifest)
            self.assertEqual(accept_storage_revision(run, state, current), manifest)
            for changed in (current | {'neural.py': 'drift'}, current | {'stage4.py': 'drift'},
                            current | {'new_model.py': 'unauthorized'}):
                with self.assertRaisesRegex(ValueError, 'frozen plan'):
                    accept_storage_revision(run, state, changed)
            with self.assertRaisesRegex(ValueError, 'frozen plan'):
                storage_revision(dict(state, protocol_id='another-run'), current)
            stage_plan = run/'plan.json'
            write_json(stage_plan, {'protocol_id': plan_fingerprint({'seed': 433}), 'seed': 433})
            self.assertEqual(checked_plan(stage_plan)['seed'], 433)
            write_json(stage_plan, {'protocol_id': 'bogus', 'seed': 433})
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                checked_plan(stage_plan)

    def test_archive_scan_keeps_scored_predictions_and_signed_split_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            run = work/'stage4_v1'
            run.mkdir()
            plan = dict(scope='out_of_fold_development', heldout_scored=False, spec={'variants': ['B0']})
            plan['protocol_id'] = plan_fingerprint(plan)
            write_json(run/'plan.json', plan)
            holdout = run/'test'/'predictions.npz'
            holdout.parent.mkdir()
            np.savez(holdout, prediction=np.zeros(500))
            cohort = work/'cache_all'/'cohort.npz'
            cohort.parent.mkdir()
            np.savez(cohort, fold=np.array([0, -1]))
            job = Job('B0', 0, 433, 30)
            folder = job.output(run)
            folder.mkdir(parents=True)
            write_json(folder/'complete.json', dict(protocol_id=plan['protocol_id'], job=vars(job),
                       validation_rows=[10, 11], checkpoints={'log': {}, 'structure': {}}))
            for policy in ('log', 'structure'):
                np.savez(folder/f'{policy}_predictions.npz', row=np.array([10, 11]), prediction=np.zeros(4000))
            protected = folder/'log_predictions.npz'
            score = run/'scoring/seed433/fold0/B0/log/complete.json'
            score.parent.mkdir(parents=True)
            write_json(score, dict(prediction_hash=digest(protected), protocol_id=plan['protocol_id']))
            before = {p: digest(p) for p in (holdout, cohort, protected, run/'plan.json', score)}
            command = [sys.executable, '-B', str(ROOT/'scripts/optimize_npz.py'), 'archives',
                       '--work', str(work), '--scope', 'stage4_v1']
            dry = subprocess.run([*command, '--dry-run'], check=True, capture_output=True, text=True)
            self.assertGreater(json.loads(dry.stdout.splitlines()[-1])['estimated_saved_bytes'], 0)
            self.assertFalse((folder.parent/'job.lock').exists())
            result = subprocess.run([*command, '--apply'], check=True, capture_output=True, text=True)
            total = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(total['scoring_receipts_protected'], 1)
            self.assertGreater(total['actual_saved_bytes'], 0)
            self.assertEqual({p: digest(p) for p in before}, before)

    def test_publication_retry_uses_latest_without_optimizer_steps(self):
        rng = np.random.default_rng(44)
        maps = np.exp(rng.normal(size=(21, 4, 24, 24))*.17)
        meta = dict(row=np.arange(21), halo=np.repeat(np.arange(7).astype(str), 3),
                    fold=np.repeat([1]*6+[0], 3), projection=np.tile(np.arange(3), 7),
                    redshift=np.zeros(21))
        cfg = read_json(ROOT/'configs/all_redshifts_rot4_logratio.json')
        cfg.update(device='cpu', precision='float32', gpu_cache=False, threads=2,
                   schedule_epochs=80, stage4_shape=[24, 24], early_stopping=False,
                   validation_every=1, profile=True)
        state = dict(config=cfg, spec={'structure_every': 5}, protocol_id='synthetic')
        job = Job('B0', 0, 433, 1, True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root/'plan.json', {'protocol_id': 'synthetic'})
            with patch('dmbench.npz_storage.flush_archive', side_effect=OSError(errno.EDQUOT, 'quota')):
                with self.assertRaises(OSError) as failure:
                    run_job(root, state, maps, meta, job)
            self.assertEqual(failure.exception.errno, errno.EDQUOT)
            self.assertFalse(job.complete(root))
            self.assertFalse(list(job.root(root).glob('.stage4-*')))
            latest = job.root(root)/'training/latest.pt'
            initial = digest(latest)
            saved = torch.load(latest, weights_only=True, map_location='cpu')
            self.assertEqual(saved['progress'][-1][-1]['epoch'], 1)
            self.assertEqual(saved['scheduler']['T_max'], 80)
            with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('already trained')):
                run_job(root, state, maps, meta, job)
            self.assertEqual(digest(latest), initial)
            self.assertTrue(job.complete(root))
            self.assertEqual(read_json(job.output(root)/'complete.json')['costs']['optimizer_steps'], 4)
            with zipfile.ZipFile(job.output(root)/'log_predictions.npz') as archive:
                self.assertTrue(all(entry.compress_type == zipfile.ZIP_DEFLATED for entry in members(archive)))
