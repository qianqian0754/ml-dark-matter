#!/usr/bin/env bash
# Run only E01-B and E01-C. E01-A and E01-D are archived Phase 4B configurations.
set -euo pipefail
python_bin=${PYTHON:-.venv/bin/python}
root=${1:-outputs/training/e01-fold1-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir "$root"
run_arm() {
    local arm=$1 model=$2 head=$3 seed=$4
    shift 4
    "$python_bin" -B -m src.train --device mps --model "$model" --head-init "$head" \
        --seed "$seed" --experiment-id "E01-$arm" --run-dir "$root/$arm-s$seed${1:+-smoke}" "$@"
}
run_arm B direct-unet zero 433 --smoke-only
run_arm C residual-unet default 433 --smoke-only
for seed in 433 434 435; do
    run_arm B direct-unet zero "$seed"
    run_arm C residual-unet default "$seed"
done
"$python_bin" -B -m src.experiment_index
"$python_bin" -B -m src.e01 "$root"
