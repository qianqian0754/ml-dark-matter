"""Prepare and verify the frozen development view without reading assessment targets."""
from hashlib import sha256
import shutil

import numpy as np

from dmbench.data import load_cache
from dmbench.io import CHANNELS, digest, write_json
from dmbench.stage5_cv.metrics import validate_density
from dmbench.stage6.padt_v2.protocol import DevelopmentMaps

from .artifacts import publication
from .models import CONFIG


def verify_cache(cache):
    if digest(cache/'cohort.npz') != CONFIG['cohort_sha256']:
        raise ValueError('The original split and row identities are required')
    raw, meta, summary = load_cache(cache)
    dev = np.flatnonzero(meta['fold'] >= 0)
    held = np.flatnonzero(meta['fold'] < 0)
    if (len(dev) != 2502 or len(held) != 624 or raw.shape != (3126, 4, 100, 100) or
            raw.dtype != np.dtype('<f8') or summary['split_seed'] != 433 or
            summary['channels'] != list(CHANNELS) or summary['redshift'] != 'all'):
        raise ValueError('Cache shape, channel order or partitions differ from the frozen cohort')
    return DevelopmentMaps(raw, meta['fold']), meta, dev

def verify_payload(maps, indices, destination=None):
    native = sha256()
    for rows in np.array_split(indices, 26):
        values = maps[rows]
        validate_density(values, (len(rows), 4, 100, 100))
        native.update(np.ascontiguousarray(values).view(np.uint8))
        if destination is not None:
            destination[rows] = values
    if native.hexdigest() != CONFIG['development_density_sha256']:
        raise ValueError('Native development density byte stream differs from the verified cache')


def prepare(cache, out=None):
    maps, meta, indices = verify_cache(cache)
    record = dict(development_projections=len(indices), development_halos=len(set(meta['halo'][indices])),
                  locked_projections=624, locked_halos=208, stored_shape=[3126, 4, 100, 100],
                  cohort_sha256=CONFIG['cohort_sha256'],
                  development_density_sha256=CONFIG['development_density_sha256'])
    if out is None:
        verify_payload(maps, indices)
        return record
    with publication(out, dict(record, operation='prepare-development', cohort_metadata=digest(cache/'cohort.json'))) as tmp:
        if tmp is not None:
            for name in ('cohort.npz', 'cohort.json'):
                shutil.copyfile(cache/name, tmp/name)
            stored = np.lib.format.open_memmap(tmp/'maps.npy', mode='w+', dtype='<f8',
                                               shape=tuple(record['stored_shape']))
            verify_payload(maps, indices, destination=stored)
            stored.flush()
            del stored
            write_json(tmp/'development.json', record)
    return record
