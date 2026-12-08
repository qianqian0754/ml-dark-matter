"""Atomic, lossless NPZ writes and audit of the frozen Stage 4 storage revision."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile

import numpy as np

from .io import digest, read_json, write_json

CHUNK = 1024 * 1024
REVISION = Path(__file__).resolve().parents[1] / 'configs/stage4_storage_v1.json'


def plan_fingerprint(state):
    fields = {key: value for key, value in state.items() if key != 'protocol_id'}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def checked_plan(path):
    state = read_json(path)
    if state['protocol_id'] != plan_fingerprint(state):
        raise ValueError(f'Plan fingerprint does not match: {path}')
    return state


def storage_revision(state, current, manifest=REVISION):
    """Accept only the reviewed transition. Every other code digest still has to match."""
    revision = read_json(manifest)
    old, new = revision['before'], revision['after']
    if (state['protocol_id'] != revision['protocol_id']
            or set(old) != {'stage4.py'}
            or set(new) != {'stage4.py', 'npz_storage.py'}
            or 'npz_storage.py' in state['code_hashes']
            or any(state['code_hashes'].get(key) != val for key, val in old.items())
            or current != (state['code_hashes'] | new)):
        raise ValueError('Stage 4 code differs from the frozen plan and the approved storage-only revision')
    return revision


def accept_storage_revision(run, state, current):
    revision = storage_revision(state, current)
    receipt = Path(run) / 'storage_revision.json'
    if not receipt.is_file() or read_json(receipt) != revision:
        raise ValueError('Stage 4 storage revision requires explicit authorization with scripts/optimize_npz.py authorize-stage4')
    return revision


def authorize_storage_revision(run):
    """Record an exact source transition separately from the immutable experiment plan."""
    run = Path(run)
    state = checked_plan(run / 'plan.json')
    current = {path.name: digest(path) for path in Path(__file__).parent.glob('*.py')}
    revision = storage_revision(state, current)
    path = run / 'storage_revision.json'
    if path.exists():
        if read_json(path) != revision:
            raise ValueError(f'Different storage revision receipt already exists: {path}')
    else:
        write_json(path, revision)
    return revision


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


def members(archive):
    entries = archive.infolist()
    names = [entry.filename for entry in entries]
    if not names or len(set(names)) != len(names) or any(
            not name.endswith('.npy') or '/' in name or '\\' in name for name in names):
        raise ValueError('Expected a flat NPZ of uniquely named NPY members')
    return entries


class ByteCounter:
    """Non-seekable sink for a full compression estimate without a staging file."""
    def __init__(self):
        self.size = 0

    def write(self, data):
        self.size += len(data)
        return len(data)

    def flush(self):
        pass


def member_digest(archive, entry):
    checksum = hashlib.sha256()
    with archive.open(entry) as stream:
        for block in iter(lambda: stream.read(CHUNK), b''):
            checksum.update(block)
    return checksum.hexdigest()


def recompress(source, destination, entries, verify=False):
    checksums = {}
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as packed:
        for entry in entries:
            with source.open(entry) as input_stream, packed.open(entry.filename, 'w', force_zip64=True) as output:
                if verify:
                    checksum = hashlib.sha256()
                    for block in iter(lambda: input_stream.read(CHUNK), b''):
                        checksum.update(block)
                        output.write(block)
                    checksums[entry.filename] = checksum.hexdigest()
                else:
                    shutil.copyfileobj(input_stream, output, length=CHUNK)
    return checksums


def archive_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def optimize_archive(path, apply=False):
    """Repack verified member bytes in place, or estimate every byte with no file writes."""
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Expected a regular archive, without links: {path}')
    with path.open('rb') as original, zipfile.ZipFile(original) as archive:
        contents = members(archive)
        if all(entry.compress_type != zipfile.ZIP_STORED for entry in contents):
            return dict(status='already_compressed', before_bytes=info.st_size, actual_saved_bytes=0)
        if not apply:
            sink = ByteCounter()
            recompress(archive, sink, contents)
            return dict(status='estimate', before_bytes=info.st_size, estimated_after_bytes=sink.size,
                        estimated_saved_bytes=max(0, info.st_size-sink.size), actual_saved_bytes=0)
        with temporary_archive(path) as (temp, stream):
            expected = recompress(archive, stream, contents, verify=True)
            flush_archive(stream)
            after = temp.stat().st_size
            if after >= info.st_size:
                return dict(status='no_savings', before_bytes=info.st_size, actual_saved_bytes=0)
            with zipfile.ZipFile(temp) as packed:
                packed_entries = members(packed)
                if ([(m.filename, m.file_size) for m in contents] !=
                        [(m.filename, m.file_size) for m in packed_entries]
                        or any(member_digest(packed, m) != expected[m.filename] for m in packed_entries)):
                    raise ValueError(f'NPZ member verification failed: {path}')
            before_sha = digest(path)
            after_sha = digest(temp)
            os.chmod(temp, stat.S_IMODE(info.st_mode))
            identity = archive_identity(info)
            if archive_identity(os.fstat(original.fileno())) != identity or archive_identity(path.lstat()) != identity:
                raise ValueError(f'Archive changed during compression: {path}')
            os.replace(temp, path)
    return dict(status='compressed', before_bytes=info.st_size, after_bytes=after,
                actual_saved_bytes=info.st_size-after, before_sha256=before_sha,
                after_sha256=after_sha, verified_members=len(expected))
