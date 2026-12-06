#!/usr/bin/env bash
#SBATCH --job-name=dm-benchmark
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set the benchmark code directory}"
: "${DM_CACHE:?Set the prepared all-redshift cache}"
: "${DM_RUN:?Set the benchmark run directory}"
: "${DM_PYTHON:?Set the benchmark Python executable}"

cd "$DM_PROJECT"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == aggregate ]]; then
    args=(benchmark-aggregate --cache "$DM_CACHE" --out "$DM_RUN")
    if [[ -n "${DM_DATA:-}" ]]; then args+=(--data "$DM_DATA"); fi
    exec "$DM_PYTHON" -B run.py "${args[@]}"
fi

job=${SLURM_ARRAY_TASK_ID:-${DM_JOB:-}}
: "${job:?Set DM_JOB to run an individual task}"
exec "$DM_PYTHON" -B run.py benchmark-run --cache "$DM_CACHE" --out "$DM_RUN" --job "$job"
