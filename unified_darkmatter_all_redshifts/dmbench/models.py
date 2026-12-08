"""Small deterministic image regressors with identical input/output semantics."""
import torch
from torch import nn
from torch.nn import functional as F


def conditioning_keys(config):
    return [key for flag,key in (('condition_redshift','redshift'),('condition_mass','mass'))
            if config.get(flag,False)]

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

def input_channels(config):
    cin=1+int(config['radius_input'])+len(conditioning_keys(config))
    if config.get('stage3_features'):
        from .architecture_features import FEATURES
        cin+=len(FEATURES)
    return cin


def make_model(family,config):
    if config.get('stage4_variant'):
        from .structure_models import model_for
        return model_for(config)
    cin=input_channels(config)
    if family=='unet':
        return UNet(cin,tuple(config['unet_widths']))
    if family=='cnn':
        return CNN(cin,config['cnn_width'])
    from .architectures import CorrectionNet,FAMILIES
    if family in FAMILIES:
        return CorrectionNet(family,cin,config)
    raise ValueError(family)

def d4_permutations(shape,device):
    height,width=shape
    if height!=width:
        raise ValueError('D4 needs square maps')
    grid=torch.arange(height*width,device=device).reshape(shape)
    turns=[torch.rot90(grid,k,(-2,-1)) for k in range(4)]
    return torch.stack([turn.flatten() for turn in turns]+[turn.flip(-1).flatten() for turn in turns])


def paired_d4(x,y,codes,permutations=None):
    if permutations is None:
        permutations=d4_permutations(x.shape[-2:],x.device)
    indices=permutations.index_select(0,torch.as_tensor(codes,device=x.device,dtype=torch.long))[:,None]
    def apply(images):
        return images.flatten(2).gather(2,indices.expand(-1,images.shape[1],-1)).reshape_as(images)
    return apply(x),apply(y)
