#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set the PADT-Net deployment path}"
: "${DM_PADT_RUN:?Set the PADT-Net output path}"
: "${DM_PADT_CV:?Set the completed Stage 5 CV or smoke path}"
run_path=$(realpath -m "$DM_PADT_RUN")
[[ "$run_path" == /home/"$USER"/* ]] ||
    { printf 'Use a new PADT-Net output under /home/%s.\n' "$USER" >&2; exit 2; }
cd "$DM_PROJECT"
source scripts/stage4_env.sh
args=(--cache "$DM_CACHE" --cv "$DM_PADT_CV" --out "$DM_PADT_RUN" --device cuda)
if [[ "${DM_PADT_SMOKE:-0}" == 1 ]]; then args+=(--smoke); fi
case "${1:?Use phase-a, fit or screen}" in
    phase-a)
        stage4_python -B -m dmbench.stage4_environment
        if [[ -n "${DM_PADT_DETAIL:-}" ]]; then args+=(--detail-run "$DM_PADT_DETAIL"); fi
        args+=(--phase phase-a)
        ;;
    fit)
        task=${SLURM_ARRAY_TASK_ID:?Specify a PADT-Net array index}
        variants=(radial-expert fixed reconstruction radial tv)
        [[ "$task" =~ ^[0-4]$ ]] || { printf 'Unknown array index %s.\n' "$task" >&2; exit 2; }
        args+=(--phase fit --variant "${variants[task]}")
        ;;
    screen)
        args+=(--phase screen)
        ;;
    *) printf 'Unknown PADT-Net phase %s.\n' "$1" >&2; exit 2 ;;
esac
stage4_python -B -m dmbench.stage6.padt "${args[@]}"
