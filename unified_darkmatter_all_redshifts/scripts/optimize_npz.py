#!/usr/bin/env python3
"""Audit and losslessly recompress published, unhashed development predictions."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmbench.io import read_json
from dmbench.npz_storage import authorize_storage_revision, checked_plan, optimize_archive


SCOPES = ('benchmark_v1', 'stage3_v1', 'stage4_v1')


def legacy_predictions(root):
    plan = checked_plan(root / 'benchmark_plan.json')
    if plan['partition'] != 'out_of_fold_development':
        raise ValueError(f'Expected a development-only archive: {root}')
    for job in plan['jobs']:
        if job['fold'] not in range(5) or not job['name'].isidentifier():
            raise ValueError(f'Unexpected frozen job identity: {job}')
        folder = root / 'jobs' / f'{job["id"]:03d}_{job["name"]}_fold{job["fold"]}'
        receipt = folder / 'complete.json'
        if not receipt.is_file():
            continue
        marker = read_json(receipt)
        if marker['job'] != job or marker['protocol_id'] != plan['protocol_id']:
            raise ValueError(f'Job receipt disagrees with the frozen plan: {receipt}')
        if not (folder / 'per_map.csv').is_file():
            raise ValueError(f'Missing archived per-map scores: {folder}')
        yield folder/'predictions.npz', marker['validation_rows'], folder/'job.lock', None


def stage4_predictions(root):
    plan = checked_plan(root / 'plan.json')
    if plan['scope'] != 'out_of_fold_development' or plan['heldout_scored']:
        raise ValueError(f'Expected a development-only Stage 4 archive: {root}')
    for lane in ('jobs', 'smoke_jobs'):
        for receipt in sorted((root / lane).glob('*/epoch_*/complete.json')):
            marker = read_json(receipt)
            job = marker['job']
            variant, fold, seed, epochs = (job[k] for k in ('variant', 'fold', 'seed', 'epochs'))
            if (marker['protocol_id'] != plan['protocol_id'] or fold not in range(5)
                    or seed not in (433, 434) or epochs not in (1, 30, 80)
                    or variant not in plan['spec']['variants'] or job['smoke'] != (lane == 'smoke_jobs')
                    or receipt.parent.parent.name != f'{variant}_fold{fold}_seed{seed}'
                    or receipt.parent.name != f'epoch_{epochs:03d}'):
                raise ValueError(f'Stage 4 receipt disagrees with the frozen plan: {receipt}')
            policies = list(marker['checkpoints'])
            if 'log' not in policies or set(policies) - {'log', 'structure'}:
                raise ValueError(f'Unexpected Stage 4 checkpoint policies: {receipt}')
            if epochs == 80:
                policies.append('epoch80')
            for policy in policies:
                score = root/'scoring'/f'seed{seed}'/f'fold{fold}'/variant/policy/'complete.json'
                yield (receipt.parent/f'{policy}_predictions.npz', marker['validation_rows'],
                       receipt.parent.parent/'job.lock', score)


def check_rows(path, rows):
    if path.is_symlink():
        raise ValueError(f'Archive is a symlink: {path}')
    with np.load(path, allow_pickle=False) as archive:
        actual = archive['row']
        if (actual.dtype.kind not in 'iu' or actual.ndim != 1 or len(actual) == 0
                or not np.array_equal(actual, rows)):
            raise ValueError(f'Archive row order differs from its development receipt: {path}')


@contextmanager
def archive_locks(locks, apply):
    if not apply:
        yield
        return
    with ExitStack() as stack:
        for lock in locks:
            lock.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(lock.open('a'))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def optimize_predictions(args):
    work = args.work.resolve(strict=True)
    scopes = args.scope or SCOPES
    sources = []
    for name in scopes:
        root = args.stage4_run.resolve(strict=True) if name == 'stage4_v1' and args.stage4_run else work/name
        candidates = stage4_predictions(root) if name == 'stage4_v1' else legacy_predictions(root)
        sources.extend(candidates)
    sources.sort(key=lambda candidate: (candidate[0].stat().st_size, str(candidate[0])))
    estimated = saved = attempted = errors = sealed = 0
    for path, rows, lock, score in sources:
        if args.limit is not None and attempted >= args.limit:
            break
        try:
            locks = [lock]
            if score is not None:
                locks.append(score.parent.with_suffix('.lock'))
            with archive_locks(locks, args.apply):
                if score is not None and score.exists():
                    print(json.dumps(dict(path=str(path), status='protected_scoring_receipt',
                                          receipt=str(score))), flush=True)
                    sealed += 1
                    continue
                # Refuse paths that escape the verified directory through a symbolic link.
                if path.resolve(strict=True) != path:
                    raise ValueError(f'Archive path contains a symlink: {path}')
                check_rows(path, rows)
                result = optimize_archive(path, apply=args.apply)
            if result['status'] != 'already_compressed':
                attempted += 1
            estimated += result.get('estimated_saved_bytes', 0)
            saved += result['actual_saved_bytes']
            print(json.dumps(dict(path=str(path), **result)), flush=True)
        except (OSError, ValueError, KeyError, BadZipFile, EOFError) as err:
            errors += 1
            print(json.dumps(dict(path=str(path), status='error', error=str(err))), flush=True)
            if args.apply:
                break
    print(json.dumps(dict(status='total', archives_in_scope=len(sources), archives_attempted=attempted,
                          scoring_receipts_protected=sealed, estimated_saved_bytes=estimated,
                          actual_saved_bytes=saved, errors=errors)), flush=True)
    return int(errors != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    compress = commands.add_parser('archives', help='Estimate or apply a lossless repack')
    compress.add_argument('--work', type=Path, required=True)
    compress.add_argument('--stage4-run', type=Path, help='Alternate location of the same frozen Stage 4 run')
    compress.add_argument('--scope', choices=SCOPES, action='append')
    compress.add_argument('--limit', type=int, help='Limit newly examined uncompressed archives')
    operation = compress.add_mutually_exclusive_group()
    operation.add_argument('--dry-run', action='store_true', help='Estimate savings without writing files (default)')
    operation.add_argument('--apply', action='store_true', help='Verify and atomically replace files; keep jobs quiescent')
    authorize = commands.add_parser('authorize-stage4', help='Record the reviewed source transition without replanning')
    authorize.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'authorize-stage4':
        print(json.dumps(authorize_storage_revision(args.run), indent=2))
        return 0
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    return optimize_predictions(args)


if __name__ == '__main__':
    raise SystemExit(main())
