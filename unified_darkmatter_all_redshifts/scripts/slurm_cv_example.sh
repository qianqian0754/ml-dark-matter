#!/usr/bin/env bash
# Example only: add your site's account/partition and activate your own environment.
# Prepare the cache and run `plan` before submitting this array.
#SBATCH --job-name=dm-cv
#SBATCH --array=0-229%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%A_%a.log
set -euo pipefail
: "${DM_PROJECT:?Set DM_PROJECT to the extracted unified_darkmatter directory}"
cd "$DM_PROJECT"
python -B run.py cv --cache work/cache_z0 --out results/formal --job "$SLURM_ARRAY_TASK_ID"
# After ALL jobs complete: select -> refit -> evaluate -> plot -> report, as in README.txt.
