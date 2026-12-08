#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail

source "${DM_PROJECT:-/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4}/scripts/stage4_env.sh"
cd "$DM_PROJECT"
action=${1:?Specify a Stage 4 action}
args=(--out "$DM_RUN" --cache "$DM_CACHE")
case "$action" in
    preflight|aggregate)
        stage4_python -B -m dmbench.stage4_environment
        exec "$DM_PYTHON" -s -B run.py "stage4-$action" "${args[@]}" \
            --benchmark "$DM_BENCHMARK" --stage3 "$DM_STAGE3"
        ;;
    promote|finalists|seed-report)
        stage4_python -B -m dmbench.stage4_environment
        exec "$DM_PYTHON" -s -B run.py "stage4-$action" "${args[@]}"
        ;;
    smoke|screen-b0|screen|resume-b0|resume|cv-b0|cv|seed-b0|seed)
        job=${SLURM_ARRAY_TASK_ID:-${DM_JOB:-}}
        : "${job:?Specify the Stage 4 array index}"
        # The Stage 4 run command checks the GPU before opening any training job.
        exec "$DM_PYTHON" -s -B run.py stage4-run "${args[@]}" --stage "$action" --job "$job"
        ;;
    *) printf 'Unknown Stage 4 action: %s\n' "$action" >&2; exit 2 ;;
esac
