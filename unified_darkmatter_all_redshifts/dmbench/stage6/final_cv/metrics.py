"""Frozen eight-metric benchmark and signed physical responses."""
from functools import cached_property

import numpy as np

from ...stage5_cv.metrics import Evaluation, METRICS as BASE_METRICS
from ...structure_metrics import high_pass, rates
from ..padt.physics import PeakAudit, RingJumps

CENTRAL = 'central_density_reduction_error_pp'
ENCLOSED = 'enclosed_mass_fraction_error_pp'
POWER = 'power_spectrum_response_error_pp'
METRICS = (BASE_METRICS[-1], *BASE_METRICS[:4], CENTRAL, ENCLOSED, POWER)
LABELS = ('Log MAE (dex)', 'Radial Change MAE (pp)', 'TV Response Error (pp)', 'Delta Correlation',
          'Sliced Wasserstein-1 (px)', 'Central Density Reduction Error (pp)',
          'Enclosed Mass Fraction Error (pp)', 'Windowed 2D Log-Density Power Spectrum Response Error (pp)')
RADII = (5,10,20)
BANDS = ('low','medium','high')
RESPONSES = ('central_density_reduction', *[f'enclosed_mass_fraction_r{r}' for r in RADII],
             'normalized_tv_reduction', *[f'power_{b}' for b in BANDS])
SUPPLEMENTARY = ('total_mass_error_pp','signed_total_mass_bias_pp','high_frequency_mae_dex','signed_radial_bias_pp',
                 'annular_jump_dex','rim_jump_dex','peak_precision','peak_recall','peak_f1','false_peaks_per_map',
                 'detail_mean','detail_std','detail_lt_055','detail_gt_145')


def nullable(x):
    return float(x) if np.isfinite(x) else None


class PhysicalResponse:
    def __init__(self, geometry):
        radius = geometry.radius
        self.core = radius < 2
        self.inner = [radius<r for r in RADII]
        self.disk = radius < 50
        h,w = radius.shape
        self.window = np.outer(np.hanning(h),np.hanning(w))
        k = np.hypot(np.fft.fftfreq(h)[:,None], np.fft.fftfreq(w)[None,:])
        self.bands = [(k>lo)&(k<=hi) for lo,hi in ((0,.05),(.05,.15),(.15,.5))]

    def physical(self, density):
        density = np.asarray(density, dtype=np.float64)
        core = density[...,self.core].mean(-1)
        disk_mass = density[...,self.disk].sum(-1)
        enclosed = np.stack([density[...,region].sum(-1)/disk_mass for region in self.inner],axis=-1)
        power, nonzero = self.power(density)
        return core, enclosed, power, nonzero

    def power(self, density):
        log = np.log10(np.asarray(density,dtype=np.float64))
        centered = log-log.mean((-2,-1),keepdims=True)
        # Uniform fields have mathematically zero power even if their mean rounded.
        centered = np.where(np.ptp(log, axis=(-2,-1),keepdims=True)==0,0.,centered)
        power = np.abs(np.fft.fft2(centered*self.window,axes=(-2,-1)))**2
        band = np.stack([power[...,use].sum(-1) for use in self.bands],axis=-1)
        # Sum the nonzero frequencies directly to avoid cancellation at k=0.
        power[...,0,0]=0.
        return band,power.sum((-2,-1))

    def signed(self, forecast, baseline):
        core, fraction, power, _ = forecast
        xcore, xfraction, xpower, nonzero = baseline
        defined = (nonzero[...,None]>0)&(xpower>1e-12*nonzero[...,None])
        ratio = np.divide(power,xpower,out=np.full(power.shape,np.nan),where=defined)
        return 100*(1-core/xcore), 100*(xfraction-fraction), 100*(1-ratio)


class Benchmark:
    def __init__(self, x, y, geometry):
        self.base = Evaluation(x,y,geometry)
        self.physical = PhysicalResponse(geometry)
        self.peaks = PeakAudit(y,geometry)
        self.rings = RingJumps(geometry)
        self.y = y
        self.x = x
        self.native_cdm = np.broadcast_to(x[:,None],y.shape)
        self.cdm = self.physical.physical(self.native_cdm[:,:1])
        self.truth = self.responses(y,self.base.truth_tv)

    def responses(self, p, tv):
        c,e,s = self.physical.signed(self.physical.physical(p),self.cdm)
        return np.concatenate((c[...,None],e,-tv[...,None],s),axis=-1)

    @cached_property
    def reference_profiles(self):
        base = self.base
        return {'cdm':(np.broadcast_to(base.cdm_profile,base.truth_profile.shape), np.zeros_like(base.truth_profile)),
                'truth':(base.truth_profile, 100*(base.truth_profile/base.cdm_profile-1))}

    def score(self, prediction, factors=None, detail=None):
        primary, diag = self.base.compare(prediction)
        responses = self.responses(prediction,diag[-1])
        errors = abs(responses-self.truth)
        scores = np.concatenate((primary[..., [4,0,1,2,3]],errors[...,0:1],
                                 errors[...,1:4].mean(-1,keepdims=True),errors[...,5:8].mean(-1,keepdims=True)),axis=-1)
        mass = 100*(prediction.sum((-2,-1),dtype=np.float64)/self.y.sum((-2,-1),dtype=np.float64)-1)
        hf = np.abs(high_pass(np.log10(prediction)-np.log10(self.y))).mean((-2,-1))
        relative = 100*(diag[0]/self.base.cdm_profile-1)
        radial = (relative-self.reference_profiles['truth'][1]).mean(-1)
        missing = np.full_like(mass,np.nan)
        jumps = self.rings(factors) if factors is not None else (missing,missing)
        details = np.stack((missing,)*4,axis=-1) if detail is None else detail
        counts = self.peaks.counts(prediction)
        peaks = [(*rates(pred,true,match).values(),false) for match,true,false,pred in counts.reshape(-1,4)]
        peak_values = np.asarray(peaks,dtype=np.float64).reshape(*mass.shape,4)
        extra = np.concatenate((np.stack((abs(mass),mass,hf,radial,*jumps),axis=-1),
                                peak_values,details),axis=-1)
        return scores,responses,errors,extra,(diag[0],relative)
