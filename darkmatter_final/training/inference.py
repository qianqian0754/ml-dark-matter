"""Positive density decoding and the original batched float32 forecast."""
import numpy as np
import torch

from ..evaluation.metrics import validate_density
from ..models import model_for
from ..models.padt import SHAPE
from ..models.identity import predict_identity
from ..models.simple_function import simple_predict
from ..models.random_forest import forest_predict


def project_positive(x,p,ratio_floor):
    if not np.isfinite(p).all():
        raise FloatingPointError('Nonfinite prediction')
    floor=np.asarray(x,dtype=float)[:,None]*ratio_floor
    changed=p<floor
    return np.maximum(p,floor),changed


@torch.inference_mode()
def forecast(model, x, device, batch_size, detail=False):
    density, factors, multipliers = [], [], []
    model.eval()
    hook = None
    if detail and hasattr(model, 'detail'):
        hook = model.detail.register_forward_hook(
            lambda _, inputs, logits: multipliers.append((1+model.amplitude*logits.float().tanh()).cpu().numpy()))
    try:
        for start in range(0, len(x), batch_size):
            tensor = torch.from_numpy(x[start:start+batch_size].astype(np.float32, copy=True)).to(device)[:, None]
            p, factor = model(tensor)
            density.append(p.cpu().numpy())
            if factor is not None:
                factors.append(factor.cpu().numpy())
    finally:
        if hook is not None:
            hook.remove()
    p = np.concatenate(density)
    validate_density(p, (len(x), 3, *SHAPE))
    return p, np.concatenate(factors) if factors else None, np.concatenate(multipliers) if multipliers else None


def analytical_predict(spec, cdm, geometry, floor):
    validate_density(cdm, (len(cdm), 100, 100))
    if spec['family']=='identity':
        return predict_identity(cdm)
    return project_positive(cdm,simple_predict(spec,cdm,geometry),floor)[0]


def random_forest_predict(forest, transform, cdm, geometry, floor):
    validate_density(cdm,(len(cdm),100,100))
    return project_positive(cdm,forest_predict(forest,cdm,transform,'log_ratio',geometry),floor)[0]


def neural_predict(name, config, stats, weights, cdm, device):
    validate_density(cdm,(len(cdm),100,100))
    model=model_for(name,config,stats,device)
    model.load_state_dict(weights,strict=True)
    return forecast(model,cdm,device,config['batch_size'])[0]
