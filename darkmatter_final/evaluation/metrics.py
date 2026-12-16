"""Five fixed errors on native positive CDM and SIDM densities."""
import numpy as np
from scipy.ndimage import gaussian_filter


def validate_density(p, shape):
    if p.shape != shape or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Expected finite, strictly positive densities on the exact assessment rows')


def pixel_radial(x, y, p, geo, truth_profile=None, cdm_profile=None):
    if truth_profile is None:
        truth_profile = geo.profile(y)
    if cdm_profile is None:
        cdm_profile = geo.profile(x)
    log_mae = np.abs(np.log10(y) - np.log10(p)).mean((-2, -1))
    radial = 100 * (np.abs(truth_profile - geo.profile(p)) / cdm_profile[:, None]).mean(-1)
    return log_mae, radial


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
