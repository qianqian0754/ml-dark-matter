"""Exact final registry and shared PADT variant construction."""
import torch
from ..config import BENCHMARK, DESIGN
from .padt import PADTNet, RADIAL
from .unet import MatchedUNet, UNet

MODELS = BENCHMARK['models']
MATCHED = 'matched-unet'
NEURAL = (MATCHED, 'padt-radial')
VARIANTS = frozenset(model for group in DESIGN.values() for model in group['models']) - {MATCHED, 'p4', RADIAL}


def model_for(name, config, stats, device, transfer=None):
    if name not in (MATCHED, RADIAL) and name not in VARIANTS:
        raise ValueError(f'Unknown neural model {name}')
    # Seed CPU module construction in isolation without changing CUDA RNG.
    if name == 'padt-physics-first':
        name = 'padt-physics'
    with torch.random.fork_rng(devices=[]):
        seed = config['seed']
        torch.random.default_generator.manual_seed(seed)
        if name == MATCHED:
            model = MatchedUNet(config, stats)
        else:
            variant = 'fixed' if name == 'padt-fixed' else name
            model = PADTNet(config, stats, variant)
            torch.random.default_generator.manual_seed(seed)
            if hasattr(model, 'unet'):
                model.unet = UNet()
            if hasattr(model, 'detail'):
                torch.random.default_generator.manual_seed(seed)
                model.detail[0].reset_parameters()
            if transfer is not None:
                model.expert.net.load_state_dict(transfer)
    return model.to(device)
