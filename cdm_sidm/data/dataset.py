"""Read approved raw array layouts without materializing the held-out densities."""
from hashlib import sha256
import math
import pickle
from pathlib import Path
import shutil
import struct

import numpy as np

from .. import PROJECT
from ..artifacts.provenance import publication, verify_output
from ..config import BENCHMARK
from ..evaluation.metrics import validate_density
from ..io import CHANNELS, digest, read_json, write_csv, write_json
from ..models.simple_logratio import MODEL as ANALYTICAL
from .geometry import Geometry
from .splits import assign_groups, check_split, partitions

FROZEN_SPLIT = PROJECT/'data/frozen_split.npz'
FRAME_LIMIT = 1024*1024


class ArrayReader(pickle._Unpickler):
    """Restricted NumPy unpickler with a seek-based view of large ndarray data."""

    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, file, path):
        super().__init__(file)
        self.file, self.path = file, path

    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'), ('numpy', 'dtype')}
        for prefix in ('numpy.core', 'numpy._core'):
            allowed |= {(prefix+'.multiarray','_reconstruct'), (prefix+'.multiarray','scalar'),
                        (prefix+'.numeric','_frombuffer')}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unsupported data global: {module}.{name}')
        if module.startswith('numpy._core') and not hasattr(np, '_core'):
            module = module.replace('numpy._core', 'numpy.core')
        return super().find_class(module, name)

    def load_frame(self):
        size, = struct.unpack('<Q', self.read(8))
        if size > FRAME_LIMIT:
            raise pickle.UnpicklingError('Unexpected bulk pickle frame')
        self._unframer.load_frame(size)

    dispatch[pickle.FRAME[0]] = load_frame

    def load_binbytes(self):
        size, = struct.unpack('<I', self.read(4))
        if size <= FRAME_LIMIT:
            self.append(self.read(size))
        else:
            if self._unframer.current_frame is not None:
                raise pickle.UnpicklingError('Expected a standalone raw NumPy buffer')
            offset = self.file.tell()
            self.file.seek(size, 1)
            self.append(_RawBuffer(offset, size))

    dispatch[pickle.BINBYTES[0]] = load_binbytes

    def reject_bulk_opcode(self):
        raise pickle.UnpicklingError('Use the supplied protocol-4 BAHAMAS pickle')

    for opcode in (pickle.BINBYTES8, pickle.BYTEARRAY8, pickle.BINUNICODE8):
        dispatch[opcode[0]] = reject_bulk_opcode

    def load_build(self):
        state = self.stack[-1]
        if isinstance(state, tuple) and len(state)==5 and isinstance(state[-1],_RawBuffer):
            _, shape, dtype, fortran, buffer = self.stack.pop()
            obj = self.stack[-1]
            if (not isinstance(obj,np.ndarray) or fortran or len(shape)!=4 or shape[1:]!=(4,100,100)
                    or dtype!=np.dtype('<f8') or math.prod(shape)*dtype.itemsize!=buffer.size):
                raise pickle.UnpicklingError('Unexpected native density array storage')
            maps=np.memmap(self.path,mode='r',offset=buffer.offset,dtype=dtype,shape=shape)
            self.stack[-1]=maps
            for key in self.memo:
                if self.memo[key] is obj:
                    self.memo[key]=maps
        else:
            super().load_build()

    dispatch[pickle.BUILD[0]] = load_build


class _RawBuffer:
    def __init__(self, offset, size):
        self.offset, self.size = offset, size


class DevelopmentMaps:
    """Check positional indices before touching the mapped array."""

    def __init__(self, maps, folds, source_rows=None):
        self._maps = maps
        self._folds = np.asarray(folds)
        self._source_rows = source_rows

    def __getitem__(self, key):
        rows, *tail = key if isinstance(key, tuple) else (key,)
        idx=np.asarray(rows)
        if (idx.dtype.kind not in 'iu' or np.any(idx<0) or np.any(idx>=len(self._folds))
                or np.any(self._folds[idx]<0)):
            raise ValueError('Only explicit development density rows are accessible')
        resolved=idx if self._source_rows is None else self._source_rows[idx]
        return self._maps[(resolved,*tail)]


class Dataset:
    def __init__(self, cache):
        self.path=Path(cache)
        self.receipt=verify_output(self.path)
        self.summary=read_json(self.path/'cohort.json')
        self.meta=read_split(self.path/'cohort.npz', smoke=self.summary['smoke'])
        raw=np.load(self.path/'maps.npy',mmap_mode='r',allow_pickle=False)
        if raw.shape!=(len(self.meta['row']),4,100,100) or raw.dtype!=np.dtype('<f8'):
            raise ValueError('Prepared density layout changed')
        self.maps=DevelopmentMaps(raw,self.meta['fold'])
        self.geometry=Geometry()
        if self.receipt['identity']['operation']!='prepare-data':
            raise ValueError('Expected a development preparation receipt')

    @property
    def smoke(self):
        return self.summary['smoke']

    def roles(self, model, fold):
        fit, outer=partitions(self.meta,fold)
        if model in ('identity', ANALYTICAL, 'rf'):
            return dict(fit=fit[:0] if model=='identity' else fit,
                        monitor=fit[:0], outer=outer)
        monitor_fold=(fold-1)%5
        monitor=fit[self.meta['fold'][fit]==monitor_fold]
        return dict(fit=fit[self.meta['fold'][fit]!=monitor_fold],monitor=monitor,outer=outer)


def read_split(path, smoke=False):
    if not smoke and digest(path)!=BENCHMARK['cohort_sha256']:
        raise ValueError('Use the authoritative frozen split manifest')
    with np.load(path,allow_pickle=False) as archive:
        meta={k:archive[k] for k in ('row','halo','match_id','redshift','projection','mass','fold')}
    rows=meta['row']
    if len(rows)==0 or not np.all(np.diff(rows)>0) or any(v.shape!=rows.shape for v in meta.values()):
        raise ValueError('Invalid row ordering or split columns')
    check_split(meta['halo'],meta['fold'])
    if not np.array_equal(assign_groups(meta['halo'],meta['mass'],seed=433),meta['fold']):
        raise ValueError('Frozen seed or cohort assignments changed')
    order=np.lexsort((meta['projection'],meta['halo']))
    halo=meta['halo'][order]
    labels=np.array([f'z={float(z)!r}|{h}' for z,h in zip(meta['redshift'],meta['match_id'])])
    if (len(rows)%3 or not np.array_equal(meta['projection'][order],np.tile([0,1,2],len(rows)//3))
            or not np.array_equal(np.repeat(np.unique(halo),3),halo) or not np.array_equal(labels,meta['halo'])
            or not np.isfinite(meta['redshift']).all()):
        raise ValueError('Expected complete snapshot halo triplets')
    if not smoke and (len(rows)!=3126 or np.count_nonzero(meta['fold']>=0)!=2502 or
                      set(meta['redshift'])!={0.,.125,.25,.375}):
        raise ValueError('Expected the frozen all-redshift cohort')
    return meta


def verify_payload(maps, indices, destination=None, *, smoke=False):
    native=sha256()
    for start in range(0,len(indices),96):
        rows=indices[start:start+96]
        values=maps[rows]
        validate_density(values,(len(rows),4,100,100))
        native.update(np.ascontiguousarray(values).view(np.uint8))
        if destination is not None:
            destination[rows]=values
    checksum=native.hexdigest()
    if not smoke and checksum!=BENCHMARK['development_density_sha256']:
        raise ValueError('Native development density bytes differ from the verified dataset')
    return checksum


def prepare_data(raw, manifest, out, *, smoke=False):
    raw, manifest, out=map(Path,(raw,manifest,out))
    if any(path.resolve().is_relative_to(out.resolve()) for path in (raw,manifest)):
        raise ValueError('Data sources and output must be disjoint')
    meta=read_split(manifest,smoke)
    with raw.open('rb',buffering=0) as file:
        metadata,maps=ArrayReader(file,raw).load()
    if (not isinstance(maps,np.memmap) or list(metadata['channels'])!=CHANNELS
            or np.asarray(metadata['mask']).shape!=maps.shape[:2]):
        raise ValueError('Expected the supplied four-channel BAHAMAS data schema')
    if maps.shape[0]==3594 and digest(manifest)!=BENCHMARK['cohort_sha256']:
        raise ValueError('Use the authoritative development assignments with the production file')
    rows=meta['row']
    for key,raw_name in (('match_id','match_id'),('redshift','redshift'),('projection','projection'),
                         ('mass','log10_M200_cdm')):
        if not np.array_equal(np.asarray(metadata[raw_name])[rows].astype(meta[key].dtype),meta[key]):
            raise ValueError(f'Raw metadata does not match the frozen {key} assignments')
    dev=np.flatnonzero(meta['fold']>=0)
    if not np.asarray(metadata['mask'],dtype=bool)[rows[dev]].all():
        raise ValueError('Expected every channel mask on frozen development rows')
    view=DevelopmentMaps(maps,meta['fold'],rows)
    checksum=verify_payload(view,dev,smoke=smoke)
    identity=dict(operation='prepare-data',cohort_sha256=digest(manifest),development_density_sha256=checksum,
                  smoke=smoke)
    with publication(out,identity) as tmp:
        if tmp is None:
            return Dataset(out).summary
        shutil.copyfile(manifest,tmp/'cohort.npz')
        density=np.lib.format.open_memmap(tmp/'maps.npy',mode='w+',dtype='<f8',shape=(len(rows),4,100,100))
        if verify_payload(view,dev,destination=density,smoke=smoke)!=checksum:
            raise ValueError('Input density bytes changed during preparation')
        density.flush()
        del density
        record=dict(channels=CHANNELS, seed=433, smoke=smoke, development_projections=len(dev),
                    development_halos=len(np.unique(meta['halo'][dev])), locked_projections=len(rows)-len(dev),
                    locked_halos=len(np.unique(meta['halo'][meta['fold']<0])),
                    shape=[len(rows),4,100,100], development_density_sha256=checksum)
        write_csv(tmp/'manifest.csv',[{k:v[i].item() for k,v in meta.items()} for i in range(len(rows))])
        write_json(tmp/'cohort.json',record)
    return record


def verify_data(cache):
    dataset=Dataset(cache)
    indices=np.flatnonzero(dataset.meta['fold']>=0)
    if verify_payload(dataset.maps,indices,smoke=dataset.smoke)!=dataset.summary['development_density_sha256']:
        raise ValueError('Prepared dataset differs from its recorded payload')
    return dataset.summary
