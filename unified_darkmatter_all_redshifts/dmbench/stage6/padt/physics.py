"""Training-only annular prior, exact reconstruction and physics-aware losses."""
import numpy as np
from torch import nn
import torch

from ...architectures import Annular, Gaussian
from ...stage5_cv.metrics import validate_density
from ...structure_metrics import PRIMARY, detect_peaks, high_pass, match_peaks, valid_region

SHAPE = (100, 100)
TERMS = ('log_mae', 'radial_mse', 'tv_response_mae_pp', 'detail_mae', 'relative_mass_mae')


def empirical_prior(maps, meta, fit_rows, geo):
    """Average linear SIDM-to-CDM ratios across projections, then equally across halos."""
    groups = {}
    for rows in np.array_split(fit_rows, max(1, (len(fit_rows)+47)//48)):
        density = maps[rows]
        validate_density(density, (len(rows), 4, *SHAPE))
        profiles = geo.profile(density)
        for halo, ratio in zip(meta['halo'][rows], profiles[:,1:] / profiles[:,:1]):
            groups.setdefault(halo, []).append(ratio)
    if not groups or any(len(part) != 3 for part in groups.values()):
        raise ValueError('Fit the empirical prior on complete training halo triplets')
    return np.stack([np.mean(part, axis=0) for part in groups.values()]).mean(0)


def normalize_numpy(base, cdm, ratio, geo):
    validate_density(base, (len(cdm), 3, *SHAPE))
    factor = geo.profile(cdm)[:,None] * ratio / geo.profile(base)
    result = base.astype(np.float64, copy=True)
    result[..., geo.disk] *= factor[..., geo.bins]
    validate_density(result, base.shape)
    return result, factor


class Reconstruction(Annular):
    def __init__(self, width=2):
        super().__init__(SHAPE, width)
        geo = self.index
        self.register_buffer('counts', torch.bincount(geo.flatten())[:self.bins].float(), persistent=False)

    def factors(self, base, x, ratio):
        return self.profile(x) * ratio / self.profile(base)

    def normalize(self, base, x, ratio):
        factor = self.factors(base, x, ratio)
        image_factor = nn.functional.pad(factor, (0,1), value=1.)[...,self.index]
        return base * image_factor, factor

    def features(self, x):
        log = x.log10()
        # Use relative pixels for stable moments in native density units.
        scaled = x / x.mean((-2,-1), keepdim=True)
        ann = self.profile(scaled).squeeze(1)
        std = (self.profile(scaled.square()).squeeze(1)-ann.square()).clamp_min(0).sqrt()
        mean = self.profile(x).squeeze(1).log10()
        gradient = nn.functional.pad(mean.diff(), (1,0), mode='replicate')
        enclosed = (ann*self.counts).cumsum(-1)
        enclosed = enclosed/enclosed[:,-1:]
        global_stats = torch.cat((log.mean((-2,-1)), log.std((-2,-1), correction=0),
                                  log.amin((-2,-1)), log.amax((-2,-1))), dim=1)
        return torch.cat((mean, std/ann, gradient, enclosed, global_stats), dim=1)


def normalized_tv(x):
    return (x.diff(dim=-1).abs().sum((-2,-1)) + x.diff(dim=-2).abs().sum((-2,-1))) / x.sum((-2,-1))


class Objectives(nn.Module):
    def __init__(self, annular, sigma):
        super().__init__()
        self.annular = annular
        self.smooth = Gaussian(sigma, SHAPE)

    def forward(self, x, target, estimate):
        log_error = estimate.log10() - target.log10()
        radial = ((self.annular.profile(estimate-target) / self.annular.profile(x)).square()).mean()
        baseline_tv = normalized_tv(x)
        mask = baseline_tv > 0
        denominator = torch.where(mask, baseline_tv, 1.)
        tv_error = 100*(normalized_tv(estimate)-normalized_tv(target)).abs()/denominator
        tv = (tv_error * mask).sum() / mask.expand_as(tv_error).sum().clamp_min(1)
        detail = (log_error - self.smooth(log_error)).abs().mean()
        mass = (estimate.sum((-2,-1))/target.sum((-2,-1))-1).abs().mean()
        return torch.stack((log_error.abs().mean(), radial, tv, detail, mass))


class RingJumps:
    """Measure correction-only discontinuities at adjacent annuli and the outer rim."""
    def __init__(self, geo):
        index = np.full(SHAPE, len(geo.counts), dtype=int)
        index[geo.disk] = geo.bins
        left = np.r_[index[:,:-1].ravel(), index[:-1,:].ravel()]
        right = np.r_[index[:,1:].ravel(), index[1:,:].ravel()]
        cut = left != right
        self.pairs = [(left[cut & region],right[cut & region]) for region in
                      ((left<len(geo.counts)) & (right<len(geo.counts)),
                       (left==len(geo.counts)) | (right==len(geo.counts)))]

    def __call__(self, factors):
        table = np.pad(np.log10(factors), ((0,0),(0,0),(0,1)))
        return tuple(np.abs(table[...,a]-table[...,b]).mean(-1) for a,b in self.pairs)


class PeakAudit:
    """The frozen Stage 4 detector and one-to-one match rule, with shared truth peaks."""
    def __init__(self, targets, geo):
        self.region = valid_region(geo)
        self.truth = [detect_peaks(z, self.region) for z in high_pass(np.log10(targets)).reshape(-1,*SHAPE)]

    def counts(self, forecast):
        counts = []
        for z, truth in zip(high_pass(np.log10(forecast)).reshape(-1,*SHAPE), self.truth):
            pred = detect_peaks(z, self.region)
            matched = len(match_peaks(pred, truth, PRIMARY[1]).left)
            counts.append((matched, len(truth), len(pred)-matched, len(pred)))
        return np.asarray(counts).reshape(len(forecast), 3, 4)
