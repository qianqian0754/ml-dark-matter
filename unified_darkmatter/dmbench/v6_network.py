"""Conditional denoising diffusion on signed SIDM-minus-CDM residuals."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
SIGMAS=(0.1,0.3,1.)
DEFAULT_STEPS=12
DEFAULT_DRAWS=8


class TimeBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1=nn.Conv2d(cin,cout,3,padding=1)
        self.conv2=nn.Conv2d(cout,cout,3,padding=1)
        self.modulation=nn.Linear(24,2*cout)

    def forward(self, x, time):
        gain,bias=self.modulation(time).chunk(2,dim=1)
        hidden=self.conv1(x)*(1+gain[:,:,None,None])+bias[:,:,None,None]
        return F.silu(self.conv2(F.silu(hidden)))


class ResidualDenoiser(nn.Module):
    def __init__(self, mean, std, scale):
        super().__init__()
        self.register_buffer("mean",torch.tensor(float(mean)))
        self.register_buffer("std",torch.tensor(float(std)))
        self.register_buffer("scale",torch.tensor(scale,dtype=torch.float32).view(1,3,1,1))
        q=torch.arange(100,dtype=torch.float32)-49.5
        self.register_buffer("radius",torch.hypot(q[:,None],q[None,:])[None,None]/50.)
        self.register_buffer("freq",torch.tensor([1.,2.,4.,8.])*math.pi)
        self.time=nn.Sequential(nn.Linear(9,24),nn.SiLU(),nn.Linear(24,24))
        self.delta_conv=nn.Conv2d(3,12,3,padding=1)
        self.context_conv=nn.Conv2d(2,8,5,padding=2)
        self.full=TimeBlock(20,12)
        self.half_block=TimeBlock(12,16)
        self.deep=TimeBlock(16,24)
        self.up=TimeBlock(40,16)
        self.fine=TimeBlock(28,12)
        self.out=nn.Conv2d(12,3,1)

    @staticmethod
    def merge(deep,skip):
        return torch.cat((skip,F.interpolate(deep,size=skip.shape[-2:],mode="bilinear",
                                              align_corners=False)),dim=1)

    def forward(self, noisy_delta, log_cdm, t):
        phase=t[:,None]*self.freq
        time=self.time(torch.cat((t[:,None],phase.sin(),phase.cos()),dim=1))
        # This convolution acts directly on the three noisy difference channels.
        delta_features=self.delta_conv(noisy_delta)
        context=self.context_conv(torch.cat(((log_cdm-self.mean)/self.std,
                                             self.radius.expand_as(log_cdm)),dim=1))
        fine=self.full(torch.cat((delta_features,context),dim=1),time)
        half=self.half_block(F.avg_pool2d(fine,2),time)
        deep=self.deep(F.avg_pool2d(half,2),time)
        up=self.up(self.merge(deep,half),time)
        return self.out(self.fine(self.merge(up,fine),time))

    def clean(self, z, velocity, alpha, beta):
        raw_relative=self.scale*(alpha*z-beta*velocity)
        # Smooth positivity constraint in the clean estimate; no spatial postprocessing.
        ratio=1.e-6+F.softplus(1.+raw_relative,beta=8.)
        return ratio-1.

    @torch.inference_mode()
    def draw(self, log_cdm, noise, steps=DEFAULT_STEPS):
        if steps<1:
            raise ValueError("steps must be positive")
        z=noise
        for step in range(steps,0,-1):
            t=step/steps
            alpha=0. if step==steps else math.cos(.5*math.pi*t)
            beta=math.sin(.5*math.pi*t)
            velocity=self(z,log_cdm,log_cdm.new_full((len(z),),t))
            relative=self.clean(z,velocity,alpha,beta)
            if step>1:
                theta=.5*math.pi*(step-1)/steps
                clean_z=relative/self.scale
                eps=(z-alpha*clean_z)/beta
                z=math.cos(theta)*clean_z+math.sin(theta)*eps
        return relative


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    net=ResidualDenoiser(ck["mean"],ck["std"],ck["scale"])
    net.load_state_dict(ck["weights"])
    return net.to(device,memory_format=torch.channels_last).eval()


@torch.inference_mode()
def generate(model, log_cdm, seeds, draws=DEFAULT_DRAWS, steps=DEFAULT_STEPS):
    """Generate independently seeded projections, with joint cross-section draws."""
    if len(seeds)!=len(log_cdm) or draws<1 or steps<1:
        raise ValueError("Provide one seed per CDM map and positive draw/step counts")
    noise=torch.stack([torch.randn((draws,3,100,100),generator=torch.Generator().manual_seed(int(s)))
                       for s in seeds])
    inputs=log_cdm.repeat_interleave(draws,0)
    flat_noise=noise.flatten(0,1)
    pieces=[]
    for x,e in zip(inputs.split(16),flat_noise.split(16)):
        pieces.append(model.draw(x,e.to(x.device).contiguous(memory_format=torch.channels_last),steps))
    return torch.cat(pieces).reshape(len(log_cdm),draws,3,100,100)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cdm",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--checkpoint",type=Path,default=ROOT/"results"/"v6.pt")
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--draws",type=int,default=DEFAULT_DRAWS)
    ap.add_argument("--steps",type=int,default=DEFAULT_STEPS)
    args=ap.parse_args()
    cdm=np.load(args.cdm,allow_pickle=False).astype(np.float64)
    if cdm.shape!=(100,100) or not (np.isfinite(cdm).all() and (cdm>0).all()):
        ap.error("Input must be a finite positive 100x100 CDM map in native linear units")
    torch.set_num_threads(4)
    x=torch.from_numpy(np.log10(cdm).astype("float32"))[None,None]
    relative=generate(load_model(args.checkpoint),x,[args.seed],args.draws,args.steps)[0].numpy()
    delta=cdm[None,None]*relative.astype(float)
    np.savez_compressed(args.out,cdm=cdm,sigmas=SIGMAS,seed=args.seed,relative_draws=relative,
                        delta_draws=delta,sidm_draws=cdm+delta,delta_mean=delta.mean(axis=0),
                        sidm_pred=cdm+delta.mean(axis=0))


if __name__=="__main__":
    main()
