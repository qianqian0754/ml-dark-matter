"""PADT-Net, its radial expert, and its exact annular constraints."""
import torch
from torch import nn

from ..data.geometry import Annular, Gaussian, Geometry
from .unet import UNet


SHAPE = (100, 100)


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


RADIAL = 'radial-expert'


class RadialExpert(nn.Module):
    def __init__(self, annular, prior, feature_mean, feature_std):
        super().__init__()
        self.annular = annular
        self.register_buffer('prior', torch.as_tensor(prior, dtype=torch.float32))
        self.register_buffer('feature_mean', torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer('feature_std', torch.as_tensor(feature_std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(len(feature_mean),128), nn.SiLU(), nn.Linear(128,64), nn.SiLU(),
                                 nn.Linear(64,75))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            features = (self.annular.features(x.float()) - self.feature_mean)/self.feature_std
        deviation = self.net(features).float().reshape(-1,3,self.annular.bins)
        return self.prior * deviation.exp()


class PADTNet(nn.Module):
    def __init__(self, config, stats, variant):
        super().__init__()
        self.annular = Reconstruction()
        self.expert = RadialExpert(self.annular, stats['prior'], stats['feature_mean'], stats['feature_std'])
        self.variant = variant
        if variant != RADIAL:
            self.unet = UNet()
            self.smooth = Gaussian(config['sigma'], SHAPE)
            self.mean, self.std = stats['log_mean'], stats['log_std']
            self.amplitude = config['detail_amplitude']
            self.register_buffer('radius', torch.from_numpy((Geometry().radius/50.).astype('float32'))[None,None],
                                 persistent=False)
            if variant != 'fixed':
                width = config['detail_width']
                self.detail = nn.Sequential(nn.Conv2d(3,width,3,padding=1,padding_mode='reflect'), nn.SiLU(),
                                            nn.Conv2d(width,3,3,padding=1,padding_mode='reflect'))
                nn.init.zeros_(self.detail[-1].weight)
                nn.init.zeros_(self.detail[-1].bias)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1,*SHAPE):
            raise ValueError('PADT-Net expects one 100 × 100 CDM image per sample')
        ratios = self.expert(x)
        if self.variant == RADIAL:
            with torch.autocast(x.device.type, enabled=False):
                return self.annular.normalize(x.float().expand(-1,3,-1,-1), x.float(), ratios)
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            log = x.log10()
            low = self.smooth(log)
            high = log-low
            features = torch.cat(((log-self.mean)/self.std,self.radius.expand(len(x),-1,-1,-1)), dim=1)
        correction = self.unet(features).float()
        modulation = 1. if self.variant == 'fixed' else 1.+self.amplitude * self.detail(
            torch.cat((features,high/self.std),dim=1)).float().tanh()
        with torch.autocast(x.device.type, enabled=False):
            z = low + self.smooth(correction*self.std) + modulation*high
            density = torch.pow(10., z)
            return self.annular.normalize(density, x, ratios)
