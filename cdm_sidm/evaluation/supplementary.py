"""Selected original Final CV supplementary diagnostics, separate from the five scores."""
import numpy as np

from ..io import SIGMAS
from ..training.monitor import normalized_tv, stable_correlation, tv_response
from .aggregation import reduce_halos

KEYS=('tv_response_error_pp','delta_correlation','total_mass_error_pp',
      'signed_radial_bias_pp','power_spectrum_response_error_pp')


class Supplementary:
    """Original TV, relative-field correlation, mass, radial and windowed 2D power definitions."""

    def __init__(self,x,y,geometry):
        self.x,self.y,self.geometry=x,y,geometry
        self.base=x[:,None]
        self.target_delta=(y-self.base)/self.base
        self.cdm_tv=normalized_tv(x)[:,None]
        self.target_tv=tv_response(y,self.cdm_tv)
        self.target_mass=y.sum((-2,-1),dtype=np.float64)
        self.cdm_profile=geometry.profile(x)[:,None]
        self.target_profile=geometry.profile(y)
        h,w=geometry.radius.shape
        self.window=np.outer(np.hanning(h),np.hanning(w))
        k=np.hypot(np.fft.fftfreq(h)[:,None],np.fft.fftfreq(w)[None,:])
        self.bands=[(k>lo)&(k<=hi) for lo,hi in ((0,.05),(.05,.15),(.15,.5))]
        self.cdm_power,nonzero=self.power(self.base)
        self.defined=(nonzero[...,None]>0)&(self.cdm_power>1e-12*nonzero[...,None])
        self.target_power=self.power_response(y)

    def power(self,density):
        band,nonzero=[],[]
        for start in range(0,len(density),32):
            log=np.log10(np.asarray(density[start:start+32],dtype=np.float64))
            centered=log-log.mean((-2,-1),keepdims=True)
            centered=np.where(np.ptp(log,axis=(-2,-1),keepdims=True)==0,0.,centered)
            power=np.abs(np.fft.fft2(centered*self.window,axes=(-2,-1)))**2
            band.append(np.stack([power[...,use].sum(-1) for use in self.bands],axis=-1))
            power[...,0,0]=0.
            nonzero.append(power.sum((-2,-1)))
        return np.concatenate(band),np.concatenate(nonzero)

    def power_response(self,density):
        power,_=self.power(density)
        ratio=np.divide(power,self.cdm_power,out=np.full(power.shape,np.nan),where=self.defined)
        return 100*(1-ratio)

    def compare(self,prediction,halo,projection):
        p=np.asarray(prediction,dtype=np.float64)
        delta=(p-self.base)/self.base
        corr=np.array([[stable_correlation(a,b) for a,b in zip(pred,true)]
                       for pred,true in zip(delta,self.target_delta)])
        tv=np.abs(tv_response(p,self.cdm_tv)-self.target_tv)
        mass=np.abs(100*(p.sum((-2,-1),dtype=np.float64)/self.target_mass-1))
        relative=100*(self.geometry.profile(p)/self.cdm_profile-1)
        truth=100*(self.target_profile/self.cdm_profile-1)
        bias=(relative-truth).mean(-1)
        power=np.abs(self.power_response(p)-self.target_power).mean(-1)
        return reduce_halos(np.stack((tv,corr,mass,bias,power),axis=-1),halo,projection)[1]


def summaries(batches):
    for model,parts in batches.items():
        pooled=np.concatenate(parts)
        for sigma,values in zip((*SIGMAS,'overall'),(*np.moveaxis(pooled,1,0),pooled.mean(1))):
            for key,col in zip(KEYS,values.T):
                valid=col[np.isfinite(col)]
                yield dict(model=model,sigma=sigma,metric=key,n_halos=len(col),n_defined_halos=len(valid),
                           value=float(valid.mean()) if len(valid) else '')


def ablation_diagnostics(evaluation, prediction, factors, halo, projection):
    """Reduce central response error and correction-only boundary jumps over halo triplets."""
    geo = evaluation.geometry
    central = np.abs(evaluation.central(prediction)-evaluation.truth_core)
    if factors is None:
        annular = rim = np.full_like(central, np.nan)
    else:
        # Original dmbench.stage6.padt.physics.RingJumps uses 4-neighbor pixel edges.
        outside = len(geo.counts)
        index = np.full(geo.disk.shape, outside, dtype=int)
        index[geo.disk] = geo.bins
        left = np.r_[index[:, :-1].ravel(), index[:-1, :].ravel()]
        right = np.r_[index[:, 1:].ravel(), index[1:, :].ravel()]
        cut = left != right
        log_factors = np.pad(np.log10(factors), ((0, 0), (0, 0), (0, 1)))
        internal = cut & (left < outside) & (right < outside)
        boundary = cut & ((left == outside) | (right == outside))
        annular, rim = (np.abs(log_factors[..., left[mask]]-log_factors[..., right[mask]]).mean(-1)
                        for mask in (internal, boundary))
    return reduce_halos(np.stack((central, annular, rim), axis=-1), halo, projection)[1]
