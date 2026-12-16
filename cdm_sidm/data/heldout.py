"""Restricted raw access for a separate CDM-only extraction and authorized scoring."""
import os

import numpy as np

from ..artifacts.provenance import publication, verify_output
from ..evaluation.metrics import validate_density
from ..io import CHANNELS, digest, write_npz_atomic
from .dataset import ArrayReader, read_split

PIXEL_BYTES=100*100*8


def heldout_metadata(split, smoke):
    meta=read_split(split,smoke=smoke)
    rows=np.flatnonzero(meta['fold']==-1)
    return {key:values[rows] for key,values in meta.items() if key!='mass'}


def _native_density(raw, meta, authorized_scoring=False):
    """Materialize only the exact byte ranges requested, one row's selected channels at a time."""
    with raw.open('rb',buffering=0) as file:
        metadata,mapped=ArrayReader(file,raw).load()
        if (not isinstance(mapped,np.memmap) or mapped.dtype!=np.dtype('<f8')
                or list(metadata['channels'])!=CHANNELS):
            raise ValueError('Unexpected raw density payload')
        rows=meta['row']
        if not len(rows) or np.min(rows)<0 or np.max(rows)>=len(mapped):
            raise ValueError('Held-out row identities are outside the raw file')
        for key in ('redshift','projection','match_id'):
            if not np.array_equal(np.asarray(metadata[key])[rows].astype(meta[key].dtype),meta[key]):
                raise ValueError(f'Held-out {key} metadata differ from the frozen cohort')
        offset=mapped.offset
        del mapped
        width=4 if authorized_scoring else 1
        if not np.asarray(metadata['mask'],bool)[rows,:width].all():
            raise ValueError('The selected channels must be available for all held-out rows')
        density=np.empty((len(rows),width,100,100),dtype='<f8')
        for i,row in enumerate(rows):
            data=os.pread(file.fileno(),width*PIXEL_BYTES,offset+int(row)*4*PIXEL_BYTES)
            if len(data)!=width*PIXEL_BYTES:
                raise ValueError('Incomplete held-out density payload')
            density[i]=np.frombuffer(data,dtype='<f8').reshape(width,100,100)
    validate_density(density,(len(rows),width,100,100))
    return density


def extract_cdm(raw,split,output,manifest,authorization):
    from ..experiments.model_artifacts import RAW
    smoke=manifest['smoke']
    if not smoke and authorization!='extract-cdm-only':
        raise ValueError('Explicit formal CDM-only extraction authorization required')
    if not smoke and raw.stat().st_size!=RAW['bytes']:
        raise ValueError('Expected the supplied raw dataset size')
    if digest(split)!=manifest['cohort_sha256']:
        raise ValueError('Input split differs from frozen model manifest')
    meta=heldout_metadata(split,smoke)
    if meta['row'].tolist()!=manifest['rows']:
        raise ValueError('Held-out row order differs from manifest')
    stat=raw.stat()
    identity=dict(operation='heldout-cdm-extract',smoke=smoke,cohort_sha256=digest(split),
                  rows=meta['row'].tolist(),raw_size=stat.st_size,raw_mtime_ns=stat.st_mtime_ns,
                  raw_basename=raw.name)
    with publication(output,identity,scope='internal_heldout_cdm') as dest:
        if dest is not None:
            density=_native_density(raw,meta)[:,0]
            write_npz_atomic(dest/'cdm.npz',cdm=density,**meta)


def open_cdm(folder,split,smoke):
    receipt=verify_output(folder)['identity']
    meta=heldout_metadata(split,smoke)
    if (receipt['operation']!='heldout-cdm-extract' or receipt['smoke']!=smoke
            or receipt['cohort_sha256']!=digest(split) or receipt['rows']!=meta['row'].tolist()):
        raise ValueError('CDM artifact does not match the held-out cohort')
    with np.load(folder/'cdm.npz',allow_pickle=False) as record:
        if set(record.files)!=set(meta)|{'cdm'} or any(not np.array_equal(record[k],v) for k,v in meta.items()):
            raise ValueError('CDM artifact has forbidden channels or conflicting row identities')
        cdm=record['cdm']
    validate_density(cdm,(len(meta['row']),100,100))
    return cdm,meta
