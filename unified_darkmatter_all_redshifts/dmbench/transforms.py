"""Three target-coordinate ablations; every fitted constant is training-only."""
from dataclasses import asdict,dataclass,field
from functools import lru_cache
import numpy as np

TARGETS=('relative','log_ratio','linear_delta')


@lru_cache(maxsize=8)
def feature_geometry(shape,width):
    from .geometry import Geometry
    return Geometry(shape,width)

@dataclass
class Transform:
    mean:float
    std:float
    linear_scale:float
    relative_scale:list
    conditioning:dict=field(default_factory=dict)
    feature_stats:dict=field(default_factory=dict)

    @classmethod
    def fit(cls,maps,indices,meta=None,keys=()):
        if not len(indices):
            raise ValueError('Empty training selection')
        # Accumulate in float64, one image at a time, without using held-out maps.
        logsum=logsq=rawsum=0.; relsum=np.zeros(3); relsq=np.zeros(3); count=0
        for i in indices:
            x=np.asarray(maps[i,0],dtype=float)
            y=np.asarray(maps[i,1:],dtype=float)
            if not (np.isfinite(x).all() and np.isfinite(y).all() and (x>0).all() and (y>0).all()):
                raise ValueError('Only finite positive training maps may fit transforms')
            l=np.log10(x); r=(y-x)/x
            logsum+=l.sum(); logsq+=np.square(l).sum(); rawsum+=x.sum()
            relsum+=r.sum((-2,-1)); relsq+=np.square(r).sum((-2,-1)); count+=x.size
        mean=logsum/count; std=np.sqrt(max(logsq/count-mean**2,0))
        relstd=np.sqrt(np.maximum(relsq/count-(relsum/count)**2,1e-12))
        if std<=0:
            raise ValueError('Zero input variance')
        conditioning={}
        for key in keys:
            values=np.asarray(meta[key][indices],dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f'Nonfinite training conditioning values for {key}')
            conditioning[key]=[float(values.mean()),float(values.std()) or 1.]
        return cls(float(mean),float(std),float(rawsum/count),relstd.tolist(),conditioning)

    def input(self,x,radius=None,metadata=None):
        log=(np.log10(np.asarray(x,dtype=float))-self.mean)/self.std
        channels=[log]
        if radius is not None:
            channels.append(np.broadcast_to(radius/50,log.shape))
        for key in ('redshift','mass'):
            if key not in self.conditioning:
                continue
            if metadata is None or key not in metadata:
                raise ValueError(f'Inference requires CDM {key} metadata')
            values=np.asarray(metadata[key],dtype=float)
            if values.shape!=(len(log),) or not np.isfinite(values).all():
                raise ValueError(f'Expected one finite {key} per map')
            mean,std=self.conditioning[key]
            channels.append(np.broadcast_to(((values-mean)/std)[:,None,None],log.shape))
        base=np.stack(channels,axis=1).astype(np.float32)
        if not self.feature_stats:
            return base
        from .architecture_features import cdm_features
        geometry=feature_geometry(tuple(x.shape[-2:]),self.feature_stats['radial_bin_width'])
        extra=cdm_features(x,self,geometry)
        mean=np.asarray(self.feature_stats['mean'],dtype=np.float32)[None,:,None,None]
        std=np.asarray(self.feature_stats['std'],dtype=np.float32)[None,:,None,None]
        return np.concatenate((base,(extra-mean)/std),axis=1)

    def target(self,x,y,kind):
        x=np.asarray(x,dtype=float)[:,None]; y=np.asarray(y,dtype=float)
        if kind=='relative':
            q=(y-x)/x/np.asarray(self.relative_scale)[None,:,None,None]
        elif kind=='log_ratio':
            q=(np.log10(y)-np.log10(x))/self.std
        elif kind=='linear_delta':
            q=(y-x)/self.linear_scale
        else:
            raise ValueError(kind)
        return q.astype(np.float32)

    def decode(self,x,q,kind):
        x=np.asarray(x,dtype=float)[:,None]; q=np.asarray(q,dtype=float)
        if kind=='relative':
            y=x*(1+q*np.asarray(self.relative_scale)[None,:,None,None])
        elif kind=='log_ratio':
            with np.errstate(over='raise',invalid='raise'):
                y=x*np.power(10.,q*self.std)
        elif kind=='linear_delta':
            y=x+q*self.linear_scale
        else:
            raise ValueError(kind)
        if not np.isfinite(y).all():
            raise FloatingPointError('Nonfinite decoded prediction; do not hide a diverged run')
        return y

    def to_dict(self):
        result=asdict(self)
        if not self.conditioning:
            result.pop('conditioning')
        if not self.feature_stats:
            result.pop('feature_stats')
        return result
