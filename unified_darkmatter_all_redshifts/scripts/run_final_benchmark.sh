#!/usr/bin/env bash
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=03:00:00
set -euo pipefail
: "${DM_PROJECT:=/home/qili/ml-project2/unified_darkmatter_all_redshifts_final_benchmark}"
: "${DM_FINAL_BENCHMARK_OUT:=/home/qili/dm_final_benchmark_v1}"
: "${DM_FINAL_CV_RUN:=/home/qili/stage6_final_cv_v1}"
: "${DM_STAGE5_CV_RUN:=/home/qili/dm_screening_stage5_cv/cv_v1}"
out=$(realpath -m "$DM_FINAL_BENCHMARK_OUT")
[[ "$out" == /home/"$USER"/* ]] ||
    { echo 'Use an independent output under personal home.' >&2; exit 2; }
cd "$DM_PROJECT"
source scripts/stage4_env.sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="/home/$USER/.cache/dm_final_benchmark_matplotlib"
exec "$DM_PYTHON" -B -s -m dmbench.final_benchmark --cache "$DM_CACHE" --cv "$DM_STAGE5_CV_RUN" \
    --final-cv "$DM_FINAL_CV_RUN" --historical-benchmark "$DM_BENCHMARK" --out "$out" "$@"
