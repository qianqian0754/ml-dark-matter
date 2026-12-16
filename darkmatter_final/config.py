"""Read the reviewed effective and nominal settings independently of the archive."""
from . import PROJECT
from .io import read_json

CONFIG_PATH = PROJECT/'configs/benchmark.json'
BENCHMARK = read_json(CONFIG_PATH)
DESIGN_PATH = PROJECT/'configs/padt_ablation.json'
DESIGN = read_json(DESIGN_PATH)
NEURAL_PATH = PROJECT/'configs/neural.json'
NEURAL_CONFIG = read_json(NEURAL_PATH)


def protocol_label(model, smoke=False):
    labels = {
        'identity': 'CDM identity · deterministic baseline',
        'simple-function-logratio': 'Mass-independent shared annular log-ratio · four fit folds',
        'simple_function': 'Signed additive radial function · fitted on four non-outer development folds',
        'rf': 'Random Forest · fitted on all four non-outer development folds',
        'matched-unet': 'Matched U-Net · three fit folds, fixed final epoch',
        'padt-radial': 'PADT-Net · three fit folds, fixed final epoch',
    }
    return 'Synthetic smoke configuration' if smoke else labels.get(model, 'PADT investigation')
