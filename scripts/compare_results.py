"""Compare full-precision five-model benchmark CSVs."""
import argparse
import csv
from math import isfinite
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdm_sidm.evaluation.metrics import METRICS
from cdm_sidm.models import MODELS


def read_benchmark(path):
    aliases = {name.casefold(): model for model, name in MODELS.items()}
    aliases.update({model: model for model in MODELS})
    aliases['simple function (log-ratio)'] = 'simple-function-logratio'
    scores = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        label = 'model' if 'model' in fields else 'method'
        missing = set((*METRICS, label)) - set(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f'{path}: missing columns {sorted(missing)} or duplicate header')
        for row in reader:
            name = (row[label] or '').strip().casefold()
            model = aliases.get(name)
            if model is None or model in scores:
                raise ValueError(f'{path}: unknown or duplicate model {name!r}')
            for metric in METRICS:
                try:
                    value = float(row[metric])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'{path}: invalid value for {model} / {metric}') from exc
                if not isfinite(value):
                    raise ValueError(f'{path}: non-finite value for {model} / {metric}')
                scores.setdefault(model, {})[metric] = value
    if missing := set(MODELS) - scores.keys():
        raise ValueError(f'{path}: missing models {sorted(missing)}')
    return scores


def compare(reference, actual, *, atol=None, rtol=None):
    """Return a nonzero status only for invalid input or a requested tolerance failure."""
    for tolerance in (atol, rtol):
        if tolerance is not None and (not isfinite(tolerance) or tolerance < 0):
            raise ValueError('Tolerance must be finite and nonnegative')
    ref, obs = read_benchmark(reference), read_benchmark(actual)
    tolerance_requested = atol is not None or rtol is not None
    differences = failed = 0
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('model', 'metric', 'reference', 'actual', 'absolute_difference', 'relative_difference', 'agreement'))
    for model in MODELS:
        for metric in METRICS:
            expected, observed = ref[model][metric], obs[model][metric]
            absolute = abs(observed - expected)
            within = absolute <= (atol or 0) + (rtol or 0) * abs(expected)
            differences += observed != expected
            failed += tolerance_requested and not within
            status = 'exact' if observed == expected else (
                ('within tolerance' if within else 'outside tolerance') if tolerance_requested else 'different'
            )
            relative = (observed - expected) / abs(expected) if expected else ''
            writer.writerow((model, metric, expected, observed, absolute, relative, status))
    print(f'{differences} of {len(MODELS) * len(METRICS)} values differ.', file=sys.stderr)
    if tolerance_requested:
        print(f'{failed} values exceed atol={atol or 0} + rtol={rtol or 0} × |reference|.', file=sys.stderr)
    return 1 if failed else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--reference', required=True, type=Path)
    cli.add_argument('--actual', required=True, type=Path)
    cli.add_argument('--atol', type=float)
    cli.add_argument('--rtol', type=float)
    args = cli.parse_args()
    try:
        return compare(**vars(args))
    except (OSError, ValueError) as exc:
        cli.exit(2, f'{exc}\n')


if __name__ == '__main__':
    sys.exit(main())
