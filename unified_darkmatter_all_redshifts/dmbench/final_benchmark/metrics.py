"""Five frozen errors and paired snapshot-halo summaries."""
from functools import cached_property

import numpy as np
from scipy.ndimage import gaussian_filter

from ..stage5.experiment import pixel_radial
from ..stage5_cv.metrics import validate_density
from ..stage6.final_cv.report import strict_halos

SPATIAL = ('log_mae_dex','lf_mae_dex','hf_mae_dex','radial_change_mae_pp')
CENTRAL = 'central_density_contrast_mae_pp'
METRICS = (*SPATIAL,CENTRAL)
LABELS = ('Log MAE (dex)','LF-MAE (dex)','HF-MAE (dex)','Radial Change MAE (pp)',
          'Central Density Contrast MAE (pp)')
ADJACENT = ('central_0p3_minus_0p1_mae_pp','central_1p0_minus_0p3_mae_pp')
SCORE_KEYS = (*METRICS,*ADJACENT)


def frequency(residual, config):
    """Frozen float32 spatial Gaussian and its complementary residual."""
    error = np.asarray(residual,dtype=np.float32)
    low = gaussian_filter(error,sigma=config['sigma_pixels'],radius=config['radius_pixels'],
                          mode=config['boundary'],axes=(-2,-1))
    return low,error-low


class Evaluation:
    def __init__(self, cdm, truth, geometry, gaussian):
        self.x = np.asarray(cdm,dtype=np.float64)
        self.y = np.asarray(truth,dtype=np.float64)
        shape = (100,100)
        validate_density(self.x,(len(cdm),*shape))
        validate_density(self.y,(len(cdm),3,*shape))
        self.geometry = geometry
        self.gaussian = gaussian
        self.core = geometry.radius<2
        self.xcore = self.x[...,self.core].mean(-1)[:,None]
        self.cdm_profile = geometry.profile(self.x)
        self.truth_profile = geometry.profile(self.y)
        self.truth_core = self.central(self.y)

    def central(self, density):
        return 100*(1-density[...,self.core].mean(axis=-1,dtype=np.float64)/self.xcore)

    def radial(self, profile):
        return 100*(profile/self.cdm_profile[:,None,:]-1)

    def compare(self, prediction):
        validate_density(prediction,self.y.shape)
        p = np.asarray(prediction,dtype=np.float64)
        # Share the original annular membership and Log/Radial implementation.
        log_mae,radial_mae = pixel_radial(self.x,self.y,p,self.geometry,self.truth_profile,self.cdm_profile)
        residual = np.log10(p)-np.log10(self.y)
        lf,hf = frequency(residual,self.gaussian)
        channels = np.stack((log_mae,np.abs(lf).mean((-2,-1),dtype=np.float64),
                            np.abs(hf).mean((-2,-1),dtype=np.float64),radial_mae),axis=-1)
        core = self.central(p)
        adjacent = np.abs(np.diff(core,axis=1)-np.diff(self.truth_core,axis=1))
        overall = np.column_stack((channels.mean(axis=1),adjacent.mean(axis=1),adjacent))
        return overall,channels,core,self.radial(self.geometry.profile(p))


def reduce_halos(values, halo, projection):
    """Retain exact triplets, including for joint three-channel projection metrics."""
    return strict_halos(values,np.asarray(halo),np.asarray(projection))


class Bootstrap:
    """One seeded set of resamples, reused for all contrasts on the same ordered halo IDs."""
    def __init__(self, count, settings):
        if not count:
            raise ValueError('Cannot bootstrap an empty development cohort')
        rng = np.random.default_rng(settings['seed'])
        self.indices = rng.integers(count,size=(settings['resamples'],count))
        self.percentiles = settings['percentiles']

    @cached_property
    def weights(self):
        n = self.indices.shape[1]
        return np.stack([np.bincount(r,minlength=n) for r in self.indices]).astype(np.float64)/n

    def interval(self, paired):
        values = np.asarray(paired,dtype=np.float64)
        if len(values)!=self.indices.shape[1] or not np.isfinite(values).all():
            raise ValueError('Bootstrap values differ from the finite paired cohort')
        n = len(values)
        draws = self.weights @ values.reshape(n,-1)
        bounds = np.percentile(draws,self.percentiles,axis=0).reshape(2,*values.shape[1:])
        return values.mean(axis=0),bounds[0],bounds[1]
