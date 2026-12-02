"""Portable paths, strict JSON, provenance, and safe NumPy-only data loading."""
import csv
import hashlib
import json
import pickle
import uuid
from pathlib import Path
import numpy as np

CHANNELS = ['CDM+baryons', 'SIDM0.1+baryons', 'SIDM0.3+baryons', 'SIDM1+baryons']
SIGMAS = (0.1, 0.3, 1.0)

class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'), ('numpy', 'dtype')}
        for prefix in ('numpy.core', 'numpy._core'):
            allowed |= {(prefix+'.multiarray', '_reconstruct'), (prefix+'.multiarray', 'scalar'), (prefix+'.numeric', '_frombuffer')}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unsupported data global: {module}.{name}')
        if module.startswith('numpy._core') and not hasattr(np, '_core'):
            module = module.replace('numpy._core', 'numpy.core')
        return super().find_class(module, name)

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

def load_source(path):
    with Path(path).open('rb') as stream:
        meta, maps = ArrayReader(stream).load()
    if list(meta['channels']) != CHANNELS or maps.ndim != 4 or maps.shape[1] != 4:
        raise ValueError('Expected the supplied BAHAMAS NCHW channel schema')
    if maps.shape[-2:] != (100, 100):
        raise ValueError('This benchmark geometry is specified for 100 by 100 maps')
    if np.asarray(meta['mask']).shape != maps.shape[:2]:
        raise ValueError('Mask shape mismatch')
    return meta, maps
