#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set the Final CV deployment path}"
: "${DM_FINAL_CV_RUN:?Set the Final CV output path}"
: "${DM_FINAL_CV_STAGE5:?Set the completed Stage 5 development CV path}"
phase=${1:?Missing phase}
run_path=$(realpath -e "$DM_FINAL_CV_RUN")
[[ "$run_path" == /home/"$USER"/* ]] || { echo 'Final CV requires a personal home output root.' >&2; exit 2; }
cd "$DM_PROJECT"
source scripts/stage4_env.sh
export MPLCONFIGDIR="$run_path/logs/matplotlib" PYTHONDONTWRITEBYTECODE=1
args=(--cache "$DM_CACHE" --cv "$DM_FINAL_CV_STAGE5" --out "$run_path" --device cuda --phase "$phase")
if [[ "${DM_FINAL_CV_SMOKE:-0}" == 1 ]]; then args+=(--smoke); fi
if [[ -n "${DM_FINAL_CV_REUSE:-}" ]]; then args+=(--legacy "$DM_FINAL_CV_REUSE"); fi
case "$phase" in
    preflight)
        budget=${2:?Missing free-space budget}
        [[ "$budget" =~ ^[0-9]+$ ]] || exit 2
        df -Pk "$run_path" | awk -v budget="$budget" 'NR==2 && $4>=budget {ok=1} END {exit !ok}' ||
            { echo 'Insufficient free space for the complete Final CV report and archives.' >&2; exit 1; }
        stage4_python -B -m dmbench.stage4_environment
        ;;
    statistics|reference-fits|transfers|spatial|forecast)
        args+=(--task "${SLURM_ARRAY_TASK_ID:?Missing Final CV task index}")
        ;;
    report) ;;
    *) echo "Unknown Final CV phase $phase" >&2; exit 2 ;;
esac
stage4_python -B -m dmbench.stage6.final_cv "${args[@]}"
