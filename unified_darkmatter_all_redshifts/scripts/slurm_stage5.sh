#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set DM_PROJECT to the Stage 5 deployment}"
: "${DM_RUN:?Set DM_RUN to the Stage 5 output path}"
source "$DM_PROJECT/scripts/stage4_env.sh"
cd "$DM_PROJECT"
action=${1:?Specify a Stage 5 action}
args=(--cache "$DM_CACHE")
case "$action" in
    e1|prepare|refine)
        stage4_python -B -m dmbench.stage4_environment
        args+=(--out "$DM_RUN")
        if [[ "$action" == refine ]]; then
            variants=(h2-control h2-transport h2-full)
            args+=(--variant "${variants[${SLURM_ARRAY_TASK_ID:?Expected a refinement array index}]}")
        fi
        ;;
    rf) args+=(--out "$DM_RUN") ;;
    explore) args+=(--benchmark "$DM_BENCHMARK" --stage3 "$DM_STAGE3" --destination "$DM_RUN/exploratory") ;;
    report)
        results="$DM_RUN/results"
        if [[ ! -d "$results" ]]; then
            stage4_python -B -m dmbench.stage5 report "${args[@]}" --out "$DM_RUN" --destination "$results"
        fi
        exec "$DM_PYTHON" -s -B -m dmbench.stage5_pdf "${args[@]}" --run "$DM_RUN" --results "$results"
        ;;
    *) printf 'Unknown Stage 5 action %s\n' "$action" >&2; exit 2 ;;
esac
exec "$DM_PYTHON" -s -B -m dmbench.stage5 "$action" "${args[@]}"
