"""Final model bindings and their shared single-CDM-map prediction contract."""
from dmbench.classical import classical_predict, forest_predict
from dmbench.io import read_json
from dmbench.neural import project_positive
from dmbench.stage5_cv.metrics import validate_density
from dmbench.stage6.padt_v2.train import forecast, model_for

from . import PROJECT

CONFIG_PATH = PROJECT/'configs/benchmark.json'
CONFIG = read_json(CONFIG_PATH)
MODELS = CONFIG['models']
NEURAL = ('matched-unet', 'padt-radial')

if tuple(MODELS) != ('identity', 'simple_function', 'rf', *NEURAL):
    raise ValueError('Final model registry differs from the reviewed specification')


def analytical_predict(spec, cdm, geometry, floor):
    if spec['family'] not in ('identity', 'simple_function'):
        raise ValueError('Unregistered analytical model')
    validate_density(cdm, (len(cdm), 100, 100))
    estimate = classical_predict(spec, cdm, geometry)
    return project_positive(cdm, estimate, floor)[0]


def random_forest_predict(forest, transform, cdm, geometry, floor):
    validate_density(cdm, (len(cdm), 100, 100))
    estimate = forest_predict(forest, cdm, transform, 'log_ratio', geometry)
    return project_positive(cdm, estimate, floor)[0]


def neural_predict(name, config, stats, weights, cdm, device):
    if name not in NEURAL:
        raise ValueError('Unregistered neural model')
    validate_density(cdm, (len(cdm), 100, 100))
    model = model_for(name, config, stats, device)
    model.load_state_dict(weights, strict=True)
    density, _, _ = forecast(model, cdm, device, config['batch_size'])
    return density
