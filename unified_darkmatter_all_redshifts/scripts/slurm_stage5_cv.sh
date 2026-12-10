#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set the Stage 5 CV deployment path}"
: "${DM_RUN:?Set the Stage 5 CV run path}"
source "$DM_PROJECT/scripts/stage4_env.sh"
cd "$DM_PROJECT"
action=${1:?Specify a Stage 5 CV phase}
run_path=$(cd "$DM_RUN" && pwd -P)
[[ "$run_path" == /home/"$USER"/* ]] ||
    { printf 'Set DM_RUN to a run directory under /home/%s.\n' "$USER" >&2; exit 2; }
args=(--out "$DM_RUN" --cache "$DM_CACHE")
case "$action" in
    preflight)
        remaining=${2:?Submit preflight with scripts/submit_stage5_cv.sh}
        [[ "$remaining" =~ ^[1-9][0-9]*$ ]] ||
            { printf 'Expected the remaining storage budget in KiB from the submission script.\n' >&2; exit 2; }
        df -Pk "$DM_RUN" | awk -v target="$remaining" 'END {exit !($4 >= target)}' ||
            { printf 'Filesystem needs %s KiB of free space for this run.\n' "$remaining" >&2; exit 1; }
        exec "$DM_PYTHON" -s -B -m dmbench.stage5_cv preflight "${args[@]}"
        ;;
    experts|forests|prepare|refine|forecast)
        index=${SLURM_ARRAY_TASK_ID:?Specify a frozen array task index}
        token=()
        if [[ "$action" == forecast && -n "${DM_HELDOUT_TOKEN:-}" ]]; then token=(--heldout-token "$DM_HELDOUT_TOKEN"); fi
        exec "$DM_PYTHON" -s -B -m dmbench.stage5_cv run "${args[@]}" --phase "$action" --job "$index" "${token[@]}"
        ;;
    report)
        token=()
        if [[ -n "${DM_HELDOUT_TOKEN:-}" ]]; then token=(--heldout-token "$DM_HELDOUT_TOKEN"); fi
        exec "$DM_PYTHON" -s -B -m dmbench.stage5_cv report "${args[@]}" "${token[@]}"
        ;;
    *) printf 'Unknown Stage 5 CV phase %s\n' "$action" >&2; exit 2 ;;
esac
