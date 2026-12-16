"""Group projection triplets, compute equal-halo summaries and physical curves."""
import numpy as np

from ..io import SIGMAS
from .metrics import SCORE_KEYS, SPATIAL
from ..config import protocol_label


def strict_halos(values, halos, projections):
    """NaNs propagate through all three views. Return one equally weighted row per halo."""
    values = np.asarray(values,dtype=float)
    ids, inverse = np.unique(halos,return_inverse=True)
    order = np.lexsort((projections,inverse))
    if (len(order)!=3*len(ids) or not np.array_equal(inverse[order],np.repeat(np.arange(len(ids)),3))
            or not np.array_equal(projections[order],np.tile(np.arange(3),len(ids)))):
        raise ValueError('Expected exactly three distinct projections for every evaluated snapshot halo')
    return ids,values[order].reshape(len(ids),3,*values.shape[1:]).mean(axis=1)


def reduce_halos(values, halo, projection):
    """Retain exact triplets, including for joint three-channel projection metrics."""
    return strict_halos(values,np.asarray(halo),np.asarray(projection))


CROSS_KEYS = tuple(f'{k}_sidm{s}' for s in SIGMAS for k in SPATIAL)


COLUMNS = (*SCORE_KEYS,*CROSS_KEYS)


CONTRASTS = ('0.3 minus 0.1','1.0 minus 0.3')


def describe(name, vals, columns, smoke, **where):
    return dict(model=name,**where,training_protocol=protocol_label(name,smoke),n_halos=len(vals),
                **{k:float(v) for k,v in zip(columns,vals.mean(axis=0))})


def summaries(data, strata, halos, smoke):
    scopes,by_slice,by_fold,by_z,per_halo = [],[],[],[],[]
    for name,values in data.items():
        scopes.append(describe(name,values[:,:len(SCORE_KEYS)],SCORE_KEYS,smoke))
        for j,sigma in enumerate(SIGMAS):
            k = len(SCORE_KEYS)+j*len(SPATIAL)
            by_slice.append(describe(name,values[:,k:k+len(SPATIAL)],SPATIAL,smoke,sigma=sigma))
        for f in np.unique(strata[:,0]).astype(int):
            by_fold.append(describe(name,values[strata[:,0]==f,:len(SCORE_KEYS)],SCORE_KEYS,smoke,fold=f))
        for z in np.unique(strata[:,1]):
            by_z.append(describe(name,values[strata[:,1]==z,:len(SCORE_KEYS)],SCORE_KEYS,smoke,redshift=float(z)))
        for halo,(fold,z),row in zip(halos,strata,values):
            per_halo.append(dict(model=name,halo=halo,fold=int(fold),redshift=float(z),n_projections=3,
                                 **{k:float(v) for k,v in zip(COLUMNS,row)}))
    return dict(overall_benchmark=scopes,per_cross_section=by_slice,per_fold=by_fold,
                per_redshift=by_z,per_halo=per_halo)


def physical_output(profiles,cores,geometry,boot):
    radial, central, contrast = [],[],[]
    for model,values in profiles.items():
        avg,lo,hi = boot.interval(values)
        for j,sigma in enumerate(SIGMAS):
            radial.extend(dict(model=model,sigma=sigma,radius_px=float(r),mean_response_pp=float(avg[j,k]),
                               ci_low_pp=float(lo[j,k]),ci_high_pp=float(hi[j,k]),n_halos=len(values))
                          for k,r in enumerate(geometry.centers))
    for model,values in cores.items():
        avg,lo,hi = boot.interval(values)
        for j,sigma in enumerate(SIGMAS):
            central.append(dict(model=model,sigma=sigma,mean_central_reduction_pp=float(avg[j]),
                                ci_low_pp=float(lo[j]),ci_high_pp=float(hi[j]),n_halos=len(values)))
        avg,lo,hi = boot.interval(np.diff(values,axis=1))
        contrast.extend(dict(model=model,contrast=name,mean_contrast_pp=float(avg[i]),
                             ci_low_pp=float(lo[i]),ci_high_pp=float(hi[i]),n_halos=len(values))
                        for i,name in enumerate(CONTRASTS))
    return radial,central,contrast
