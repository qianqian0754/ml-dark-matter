"""Stage 4 models with the original U-Net as their global branch."""
from torch import nn
from torch.nn import functional as F
import torch

from .architectures import Gaussian
from .models import UNet


class LocalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(24, 24, 3, dilation=dilation, padding=dilation, padding_mode='reflect'),
            nn.GroupNorm(8, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, dilation=dilation, padding=dilation, padding_mode='reflect'),
            nn.GroupNorm(8, 24),
        )

    def forward(self, x):
        return F.silu(x+self.layers(x))


class DetailModel(nn.Module):
    def __init__(self, shape, gated):
        super().__init__()
        self.gated = gated
        self.global_branch = UNet(2, (16, 32, 64))
        self.filters = nn.ModuleDict({str(s): Gaussian(s, shape) for s in (1, 2, 4)})
        self.local_branch = nn.Sequential(
            nn.Conv2d(8, 24, 3, padding=1, padding_mode='reflect'),
            nn.GroupNorm(8, 24), nn.SiLU(),
            LocalBlock(1), LocalBlock(2), LocalBlock(1),
            nn.Conv2d(24, 6 if gated else 3, 1),
        )
        nn.init.zeros_(self.local_branch[-1].weight)
        nn.init.zeros_(self.local_branch[-1].bias)

    @property
    def component_names(self):
        return ('background', 'detail', 'gate') if self.gated else ('background', 'detail')

    def outputs(self, x):
        raw = self.global_branch(x)
        with torch.autocast(x.device.type, enabled=False):
            density = x[:, :1].float()
            background = self.filters['2'](raw.float())
            high = [density-self.filters[str(s)](density) for s in (1, 2, 4)]
        local = self.local_branch(torch.cat((x.float(), *high, background), dim=1))
        with torch.autocast(x.device.type, enabled=False):
            local = local.float()
            if self.gated:
                logits, detail = local.chunk(2, dim=1)
                gate = 2*torch.sigmoid(logits)
            else:
                detail = local
            detail = detail-self.filters['2'](detail)
            if self.gated:
                return background+(gate-1)*high[1]+detail, (background, detail, gate)
            return background+detail, (background, detail)

    def forward(self, x):
        return self.outputs(x)[0]


def model_for(config):
    variant = config['stage4_variant']
    if variant.startswith(('F3', 'F5')):
        return DetailModel(config['stage4_shape'], gated=variant.startswith('F5'))
    if variant == 'B0' or variant.startswith(('F1', 'F2')):
        return UNet(2, (16, 32, 64))
    raise ValueError(f'Unknown structure variant: {variant}')
