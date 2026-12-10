"""Single-CDM-map log-density detail correction with reflected boundaries."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from ..stage4_preflight import BETAS
from ..stage5_cv.metrics import validate_density

FILTER_SIGMAS = (.5, 1., 2.)
ALPHAS = BETAS


@dataclass(frozen=True)
class Setting:
    filter_sigma_px: float | None
    alpha: float

    @property
    def name(self):
        return 'unet' if self.alpha == 0 else f's{self.filter_sigma_px:g}_a{self.alpha:g}'


BASELINE = Setting(None, 0.)


def grid():
    # All three zero-alpha cells are the same forecast, evaluated once.
    return (BASELINE, *(Setting(s, a) for s in FILTER_SIGMAS for a in ALPHAS if a))


def high_pass(log_density, sigma):
    """Subtract a spatial Gaussian, using the Stage 4 reflection and support in float64."""
    value = np.asarray(log_density, dtype=np.float64)
    return value - gaussian_filter(value, sigma, axes=(-2, -1), mode='reflect', radius=round(4*sigma))


class DetailBlend:
    def __init__(self, cdm, base):
        cdm, base = np.asarray(cdm), np.asarray(base)
        if cdm.ndim != 3 or min(cdm.shape) == 0:
            raise ValueError('Expected one CDM map per projection in the batch')
        validate_density(cdm, cdm.shape)
        validate_density(base, (len(cdm), 3, *cdm.shape[-2:]))
        self.base = base
        self.log_base = np.log10(base.astype(np.float64, copy=False))
        self.log_cdm = np.log10(cdm.astype(np.float64, copy=False))

    def correction(self, sigma):
        return high_pass(self.log_cdm, sigma)[:, None] - high_pass(self.log_base, sigma)

    def predictions(self, settings):
        last_sigma, difference = None, None
        for setting in settings:
            if setting.alpha == 0:
                yield setting, self.base
                continue
            if setting.filter_sigma_px not in FILTER_SIGMAS or setting.alpha not in ALPHAS:
                raise ValueError('Settings are outside the frozen Stage 6 grid')
            if setting.filter_sigma_px != last_sigma:
                last_sigma = setting.filter_sigma_px
                difference = self.correction(last_sigma)
            with np.errstate(over='raise', invalid='raise'):
                estimate = np.power(10., self.log_base + setting.alpha * difference)
            validate_density(estimate, self.base.shape)
            yield setting, estimate


def preserve_details(cdm, base, sigma, alpha):
    """Return three SIDM predictions given one CDM image and its frozen U-Net output."""
    blend = DetailBlend(np.asarray(cdm)[None], np.asarray(base)[None])
    return next(blend.predictions((Setting(sigma, alpha),)))[1][0]
