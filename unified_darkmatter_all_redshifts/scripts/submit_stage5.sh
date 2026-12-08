#!/usr/bin/env bash
# Submit one Stage 5 phase after its prerequisites are complete.
set -euo pipefail
: "${DM_PROJECT:?Set DM_PROJECT to the Stage 5 deployment}"
: "${DM_RUN:?Set DM_RUN to the Stage 5 output path}"
source "$DM_PROJECT/scripts/stage4_env.sh"
cd "$DM_PROJECT"
action=${1:?Use explore, e1, rf, prepare, refine or report}
mkdir -p "$DM_RUN/logs"
opts=(--parsable --export=ALL --chdir="$DM_PROJECT" --account=cs-433 --qos=academic --partition=l40s
      --gres=gpu:1 --cpus-per-task=4 --mem=20G --job-name="dm-stage5-$action")
case "$action" in
    explore) time_limit=01:30:00 ;;
    e1|rf|prepare|report) time_limit=01:00:00 ;;
    refine)
        time_limit=01:00:00
        pending=$(stage4_python -B -m dmbench.stage5 pending --out "$DM_RUN")
        if [[ -z "$pending" ]]; then
            printf 'All three refinement variants are complete.\n'
            exit 0
        fi
        opts+=(--array="$pending%3")
        ;;
    *) printf 'Unknown Stage 5 action %s\n' "$action" >&2; exit 2 ;;
esac
queue=$(squeue --noheader --user "$USER" --partition l40s --format '%j')
if awk -v name="dm-stage5-$action" '$0==name {running=1} END {exit !running}' <<< "$queue"; then
    printf 'A Stage 5 %s job is already queued.\n' "$action" >&2
    exit 1
fi
log_name=$action-%j.log
if [[ "$action" == refine ]]; then log_name=$action-%A_%a.log; fi
sbatch "${opts[@]}" --time="$time_limit" --output="$DM_RUN/logs/$log_name" scripts/slurm_stage5.sh "$action"
