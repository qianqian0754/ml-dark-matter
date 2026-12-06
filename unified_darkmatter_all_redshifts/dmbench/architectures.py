"""Residual correction predictors with optional spatial and annular constraints."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import Geometry

FAMILIES = ('residual', 'residual_features', 'residual_scales', 'residual_hybrid')
BANDS = ('coarse', 'mid', 'fine')


def component_names(family):
    if family == 'residual_scales':
        return BANDS
    if family == 'residual_hybrid':
        return ('radial', *BANDS)
    return ()


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilations=(1, 1)):
        super().__init__()
        groups = math.gcd(channels, 8)
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilations[0], dilation=dilations[0], bias=False),
            nn.GroupNorm(groups, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=dilations[1], dilation=dilations[1], bias=False),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(math.gcd(out_channels, 8), out_channels), nn.SiLU())


def resize(x, shape):
    return F.interpolate(x, size=shape, mode='bilinear', align_corners=False)


class ResidualBackbone(nn.Module):
    def __init__(self, in_channels, widths):
        super().__init__()
        a, b, c = widths
        self.stem = nn.Sequential(conv(in_channels, a), ResidualBlock(a))
        self.half_encoder = nn.Sequential(conv(a, b, 2), ResidualBlock(b))
        self.quarter_encoder = nn.Sequential(conv(b, c, 2), ResidualBlock(c, (1, 2)), ResidualBlock(c, (3, 4)))
        self.context = nn.Sequential(nn.Conv2d(c, c//2, 1), nn.SiLU(), nn.Conv2d(c//2, c, 1))
        self.half_decoder = nn.Sequential(conv(c+b, b), ResidualBlock(b))
        self.full_decoder = nn.Sequential(conv(b+a, a), ResidualBlock(a))

    def forward(self, x):
        full = self.stem(x)
        half = self.half_encoder(full)
        quarter = self.quarter_encoder(half)
        quarter = quarter + self.context(quarter.mean((-2, -1), keepdim=True))
        coarse = self.half_decoder(torch.cat((half, resize(quarter, half.shape[-2:])), dim=1))
        fine = self.full_decoder(torch.cat((full, resize(coarse, full.shape[-2:])), dim=1))
        return fine, coarse, quarter


def head(in_channels):
    layer = nn.Conv2d(in_channels, 3, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def reflect_indices(length, radius):
    # Half-sample reflection, matching scipy.ndimage mode='reflect'.
    indices = torch.arange(-radius, length+radius) % (2*length)
    return torch.minimum(indices, 2*length-1-indices)


class Gaussian(nn.Module):
    def __init__(self, sigma, shape):
        super().__init__()
        radius = round(4*sigma)
        offsets = torch.arange(-radius, radius+1, dtype=torch.float64)
        kernel = torch.exp(-.5*(offsets/sigma).square())
        self.register_buffer('kernel', (kernel/kernel.sum()).float(), persistent=False)
        self.register_buffer('rows', reflect_indices(shape[0], radius), persistent=False)
        self.register_buffer('cols', reflect_indices(shape[1], radius), persistent=False)

    def forward(self, x):
        n, c, h, w = x.shape
        # A shared separable kernel, using the batch axis to avoid depthwise conv dispatch.
        flat = x.reshape(n*c, 1, h, w)
        horizontal = F.conv2d(flat.index_select(-1, self.cols), self.kernel.view(1, 1, 1, -1))
        smooth = F.conv2d(horizontal.index_select(-2, self.rows), self.kernel.view(1, 1, -1, 1))
        return smooth.reshape_as(x)


class Annular(nn.Module):
    """Orthogonal annular mean projection on the disk, zero in the corners."""
    def __init__(self, shape, width):
        super().__init__()
        geo = Geometry(shape, width)
        self.bins = len(geo.counts)
        index = np.full(shape, self.bins, dtype=np.int64)
        index[geo.disk] = geo.bins
        self.register_buffer('weights', torch.from_numpy(geo.matrix.reshape(self.bins, -1)), persistent=False)
        self.register_buffer('index', torch.from_numpy(index), persistent=False)

    def profile(self, x):
        return x.flatten(-2) @ self.weights.T

    def lift(self, profiles):
        padded = F.pad(profiles, (0, 1))
        return padded[..., self.index]

    def residual(self, x):
        return x-self.lift(self.profile(x))


class CorrectionNet(nn.Module):
    def __init__(self, family, in_channels, config):
        super().__init__()
        widths = tuple(config.get('stage3_widths', (24, 40, 64)))
        self.backbone = ResidualBackbone(in_channels, widths)
        self.component_names = component_names(family)
        self.fine_head = head(widths[0])
        self.hybrid = family == 'residual_hybrid'
        if self.component_names:
            shape = tuple(config['stage3_shape'])
            self.mid_head = head(widths[1])
            self.coarse_head = head(widths[2])
            self.blur2 = Gaussian(2, shape)
            self.blur8 = Gaussian(8, shape)
        if self.hybrid:
            self.annular = Annular(shape, config['radial_bin_width'])
            # Within-annulus CDM mean and variation, plus global input summaries.
            radial_inputs = 2*self.annular.bins+in_channels
            self.radial_net = nn.Sequential(nn.Linear(radial_inputs, 64), nn.SiLU(), nn.Linear(64, 3*self.annular.bins))
            nn.init.zeros_(self.radial_net[-1].weight)
            nn.init.zeros_(self.radial_net[-1].bias)

    def outputs(self, x):
        fine, mid, coarse = self.backbone(x)
        fine = self.fine_head(fine)
        if not self.component_names:
            return fine, ()
        mid = resize(self.mid_head(mid), x.shape[-2:])
        coarse = resize(self.coarse_head(coarse), x.shape[-2:])
        with torch.autocast(x.device.type, enabled=False):
            fine, mid, coarse = (field.float() for field in (fine, mid, coarse))
            radial_inputs = None
            if self.hybrid:
                fine, mid, coarse = (self.annular.residual(field) for field in (fine, mid, coarse))
                z = x[:, :1].float()
                mean = self.annular.profile(z).squeeze(1)
                var = (self.annular.profile(z.square()).squeeze(1)-mean.square()).clamp_min(1e-8)
                radial_inputs = torch.cat((mean, var.sqrt(), x.float().mean((-2, -1))), dim=1)
            g2_mid, g2_fine = self.blur2(torch.cat((mid, fine), dim=1)).chunk(2, dim=1)
            g8_coarse, g8_mid = self.blur8(torch.cat((coarse, mid), dim=1)).chunk(2, dim=1)
            components = (g8_coarse, g2_mid-g8_mid, fine-g2_fine)
            if self.hybrid:
                radial = self.radial_net(radial_inputs).view(len(x), 3, self.annular.bins)
                components = (self.annular.lift(radial), *(self.annular.residual(field) for field in components))
            return sum(components), components

    def forward(self, x):
        return self.outputs(x)[0]
