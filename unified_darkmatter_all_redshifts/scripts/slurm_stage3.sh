#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set the Stage 3 code directory}"
: "${DM_CACHE:?Set the prepared all-redshift cache}"
: "${DM_RUN:?Set the Stage 3 experiment directory}"
: "${DM_PYTHON:?Set the Kuma Python executable}"
cd "$DM_PROJECT"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-fit}" in
    smoke)
        : "${DM_SMOKE:?Set the separate GPU smoke directory}"
        "$DM_PYTHON" -B -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'
        for job in 0 1 2 3; do
            "$DM_PYTHON" -B run.py stage3-run --cache "$DM_CACHE" --out "$DM_SMOKE" --job "$job"
        done
        ;;
    fit)
        job=${SLURM_ARRAY_TASK_ID:-${DM_JOB:-}}
        : "${job:?Set the Stage 3 task ID}"
        exec "$DM_PYTHON" -B run.py stage3-run --cache "$DM_CACHE" --out "$DM_RUN" --job "$job"
        ;;
    aggregate)
        args=(stage3-aggregate --cache "$DM_CACHE" --out "$DM_RUN")
        if [[ -n "${DM_BENCHMARK:-}" ]]; then args+=(--benchmark "$DM_BENCHMARK"); fi
        if [[ -n "${DM_REPORT_OUT:-}" ]]; then args+=(--destination "$DM_REPORT_OUT"); fi
        exec "$DM_PYTHON" -B run.py "${args[@]}"
        ;;
    tta)
        : "${DM_MODEL:?Set the chosen architecture to e1, e2, e3 or e4}"
        exec "$DM_PYTHON" -B run.py stage3-tta --cache "$DM_CACHE" --out "$DM_RUN" \
            --model "$DM_MODEL" --destination "$DM_RUN/tta_$DM_MODEL/results"
        ;;
    *) printf 'Use smoke, fit, aggregate, or tta\n' >&2; exit 2 ;;
esac
