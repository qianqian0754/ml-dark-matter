#!/usr/bin/env bash
#SBATCH --job-name=dm-screen
#SBATCH --array=0-3%4
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append
set -euo pipefail

: "${DM_PROJECT:?Set DM_PROJECT to the all-redshift pipeline directory}"
: "${DM_CACHE:?Set DM_CACHE to the prepared all-redshift cache}"
: "${DM_RUN:?Set DM_RUN to the planned experiment directory}"
: "${DM_PYTHON:?Set DM_PYTHON to the Python executable in the CUDA environment}"
job=${SLURM_ARRAY_TASK_ID:-${DM_JOB:-}}
: "${job:?Set DM_JOB for an individual submission}"
args=(screen --cache "$DM_CACHE" --out "$DM_RUN" --job "$job")
if [[ -n "${DM_UNTIL:-}" ]]; then
    args+=(--until "$DM_UNTIL")
fi
cd "$DM_PROJECT"
export MPLBACKEND=Agg
exec "$DM_PYTHON" -B run.py "${args[@]}"
