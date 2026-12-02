"""Small deterministic image regressors with identical input/output semantics."""
import torch
from torch import nn
from torch.nn import functional as F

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

class CNN(nn.Sequential):
    """Five stride-one 3x3 convolutions: 11x11 interior receptive field."""
    def __init__(self,cin=2,width=32):
        layers=[]
        for input_width in (cin,width,width,width):
            layers.extend([nn.Conv2d(input_width,width,3,padding=1,padding_mode='reflect'),nn.ReLU()])
        head=nn.Conv2d(width,3,3,padding=1,padding_mode='reflect')
        nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
        super().__init__(*layers,head)

def make_model(family,config):
    cin=2 if config['radius_input'] else 1
    if family=='unet':
        return UNet(cin,tuple(config['unet_widths']))
    if family=='cnn':
        return CNN(cin,config['cnn_width'])
    raise ValueError(family)

def paired_d4(x,y,codes):
    def apply(a,code):
        a=torch.rot90(a,int(code)%4,(-2,-1))
        return torch.flip(a,(-1,)) if int(code)>=4 else a
    return torch.stack([apply(a,c) for a,c in zip(x,codes)]),torch.stack([apply(a,c) for a,c in zip(y,codes)])
