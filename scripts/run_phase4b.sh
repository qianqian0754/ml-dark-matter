#!/usr/bin/env bash
# Run the fixed Phase 4B matrix from the repository root.
set -euo pipefail
device=${1:-auto}
python_bin=${PYTHON:-.venv/bin/python}
root=${2:-outputs/training/phase4b-fold1-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir "$root"
for model in direct-unet residual-unet; do
    "$python_bin" -B -m src.train --device "$device" --model "$model" --seed 433 \
        --smoke-only --run-dir "$root/smoke-$model"
done
for seed in 433 434 435; do
    for model in direct-unet residual-unet residual-cnn; do
        if [[ "$model" == residual-cnn && "$seed" == 433 ]]; then continue; fi
        "$python_bin" -B -m src.train --device "$device" --model "$model" --seed "$seed" \
            --run-dir "$root/$model-s$seed"
    done
done
