"""Scientific schema, deterministic receipts and exact NPZ persistence."""
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid
import zipfile

import numpy as np


CHANNELS = ['CDM+baryons', 'SIDM0.1+baryons', 'SIDM0.3+baryons', 'SIDM1+baryons']


SIGMAS = (0.1, 0.3, 1.0)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError('Cannot write an empty table')
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


@contextmanager
def temporary_archive(path):
    """Use the target filesystem, and remove partial data on any ordinary exception."""
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, 'w+b') as stream:
            yield temp, stream
    finally:
        temp.unlink(missing_ok=True)


def flush_archive(stream):
    stream.flush()
    os.fsync(stream.fileno())


def same_array_bytes(actual, expected):
    return (actual.dtype == expected.dtype and actual.shape == expected.shape
            and np.array_equal(np.ascontiguousarray(actual).reshape(-1).view(np.uint8),
                               np.ascontiguousarray(expected).reshape(-1).view(np.uint8)))


def write_npz_atomic(path, **arrays):
    """Write and read back standard DEFLATE NPZ, preserving exact dtype and bits."""
    path = Path(path)
    with temporary_archive(path) as (temp, stream):
        with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for key, array in arrays.items():
                with archive.open(f'{key}.npy', 'w', force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asarray(array), allow_pickle=False)
        flush_archive(stream)
        with np.load(temp, allow_pickle=False) as archive:
            if archive.files != list(arrays) or any(
                    not same_array_bytes(archive[key], np.asarray(value)) for key, value in arrays.items()):
                raise ValueError(f'NPZ read-back verification failed: {path}')
        os.replace(temp, path)
