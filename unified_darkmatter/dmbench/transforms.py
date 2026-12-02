"""Three target-coordinate ablations; every fitted constant is training-only."""
from dataclasses import asdict,dataclass
import numpy as np

TARGETS=('relative','log_ratio','linear_delta')

@dataclass
class Transform:
    mean:float
    std:float
    linear_scale:float
    relative_scale:list

    @classmethod
    def fit(cls,maps,indices):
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
        return cls(float(mean),float(std),float(rawsum/count),relstd.tolist())

    def input(self,x,radius=None):
        log=(np.log10(np.asarray(x,dtype=float))-self.mean)/self.std
        if radius is None:
            return log[:,None].astype(np.float32)
        return np.stack((log,np.broadcast_to(radius/50,log.shape)),axis=1).astype(np.float32)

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
        return asdict(self)
