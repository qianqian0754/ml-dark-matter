"""Original lightweight U-Net and the fit-matched log-ratio model."""
import torch
from torch import nn
from torch.nn import functional as F

from ..data.geometry import Geometry
SHAPE = (100, 100)


def block(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,padding_mode='reflect'),nn.ReLU(),
                         nn.Conv2d(cout,cout,3,padding=1,padding_mode='reflect'),nn.ReLU())


class UNet(nn.Module):
    def __init__(self,cin=2,widths=(16,32,64)):
        super().__init__()
        self.encoders=nn.ModuleList([block(i,o) for i,o in zip((cin,*widths[:-2]),widths[:-1])])
        self.bottleneck=block(widths[-2],widths[-1])
        self.decoders=nn.ModuleList([block(a+b,b) for a,b in zip(reversed(widths[1:]),reversed(widths[:-1]))])
        self.head=nn.Conv2d(widths[0],3,1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self,x):
        skips=[]
        for layer in self.encoders:
            x=layer(x); skips.append(x); x=F.max_pool2d(x,2)
        x=self.bottleneck(x)
        for layer,skip in zip(self.decoders,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            x=layer(torch.cat((x,skip),dim=1))
        return self.head(x)


class MatchedUNet(nn.Module):
    def __init__(self, config, stats):
        super().__init__()
        self.unet = UNet()
        self.mean, self.std = stats['log_mean'], stats['log_std']
        self.floor = config['positive_ratio_floor']
        self.register_buffer('radius', torch.from_numpy((Geometry().radius/50.).astype('float32'))[None, None],
                             persistent=False)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, *SHAPE):
            raise ValueError('Expected one 100 × 100 CDM map')
        features = torch.cat(((x.float().log10()-self.mean)/self.std, self.radius.expand(len(x), -1, -1, -1)), 1)
        correction = self.unet(features)
        with torch.autocast(x.device.type, enabled=False):
            return torch.maximum(x.float() * torch.pow(10., correction.float()*self.std), x.float()*self.floor), None
