#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set the deployed Stage 6 v2 path}"
: "${DM_PADT_RUN:?Set the Stage 6 v2 output path}"
: "${DM_PADT_CV:?Set the completed Stage 5 run path}"
: "${DM_PADT_PHASE_A:?Set the verified Stage 6 v1 Phase A parent directory}"
run_path=$(realpath -e "$DM_PADT_RUN")
[[ "$run_path" == /home/"$USER"/* ]] || { echo 'Use a home directory for the run.' >&2; exit 2; }
cd "$DM_PROJECT"
source scripts/stage4_env.sh
export MPLCONFIGDIR="$run_path/logs/matplotlib" PYTHONDONTWRITEBYTECODE=1
args=(--version "${DM_PADT_VERSION:-v2}" --cache "$DM_CACHE" --cv "$DM_PADT_CV" --phase-a "$DM_PADT_PHASE_A" --out "$run_path" --device cuda)
if [[ "${DM_PADT_SMOKE:-0}" == 1 ]]; then args+=(--smoke); fi
case "${1:?Missing Stage 6 v2 phase}" in
    preflight)
        budget=${2:?Missing free-space budget}
        [[ "$budget" =~ ^[0-9]+$ ]] || exit 2
        df -Pk "$run_path" | awk -v budget="$budget" 'NR==2 && $4>=budget {ok=1} END {exit !ok}' ||
            { echo 'Insufficient available filesystem space in the home run directory.' >&2; exit 1; }
        stage4_python -B -m dmbench.stage4_environment
        args+=(--phase preflight)
        ;;
    radial) args+=(--phase fit --task radial-expert) ;;
    matched) args+=(--phase fit --task matched-unet) ;;
    spatial)
        index=${SLURM_ARRAY_TASK_ID:?Missing Stage 6 v2 array index}
        variants=(padt-fixed padt-adaptive padt-radial padt-tv-low padt-tv-strong padt-physics)
        if [[ "${DM_PADT_VERSION:-v2}" == v2.1 ]]; then variants+=(padt-physics-first); fi
        [[ "$index" =~ ^[0-6]$ ]] && (( index < ${#variants[@]} )) || exit 2
        args+=(--phase fit --task "${variants[index]}")
        ;;
    references|calibration|assessment) args+=(--phase "$1") ;;
    *) echo "Unknown Stage 6 v2 phase $1" >&2; exit 2 ;;
esac
stage4_python -B -m dmbench.stage6.padt_v2 "${args[@]}"
