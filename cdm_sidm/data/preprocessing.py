"""Fit-only image preprocessing and paired rotations."""
from dataclasses import asdict, dataclass
import numpy as np
import torch


def d4_numpy(a, code):
    if code not in range(8) or a.shape[-2]!=a.shape[-1]:
        raise ValueError('D4 needs square maps and code 0..7')
    a=np.rot90(a,code%4,axes=(-2,-1))
    return np.flip(a,axis=-1) if code>=4 else a


def augmentation_mode(config):
    mode = config.get('augmentation', 'random_d4' if config.get('augment_d4', False) else 'none')
    if mode not in ('none', 'random_d4', 'rot4'):
        raise ValueError(f'Unknown augmentation mode: {mode}')
    return mode


def training_views(n, config):
    """Virtual views: no additional image arrays, no validation/test expansion."""
    if augmentation_mode(config) == 'rot4':
        return np.repeat(np.arange(n),4),np.tile(np.arange(4),n)
    return np.arange(n),np.zeros(n,dtype=int)


def d4_permutations(shape,device):
    height,width=shape
    if height!=width:
        raise ValueError('D4 needs square maps')
    grid=torch.arange(height*width,device=device).reshape(shape)
    turns=[torch.rot90(grid,k,(-2,-1)) for k in range(4)]
    return torch.stack([turn.flatten() for turn in turns]+[turn.flip(-1).flatten() for turn in turns])


def paired_d4(x,y,codes,permutations=None):
    if permutations is None:
        permutations=d4_permutations(x.shape[-2:],x.device)
    indices=permutations.index_select(0,torch.as_tensor(codes,device=x.device,dtype=torch.long))[:,None]
    def apply(images):
        return images.flatten(2).gather(2,indices.expand(-1,images.shape[1],-1)).reshape_as(images)
    return apply(x),apply(y)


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
