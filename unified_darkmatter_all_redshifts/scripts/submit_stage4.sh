#!/usr/bin/env bash
# Submit one audited phase. Pending indices form a bounded, resumable array.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/stage4_env.sh"
cd "$DM_PROJECT"
action=${1:?Specify the Stage 4 phase}
case "$action" in
    preflight|promote|finalists|aggregate|seed-report)
        indices=''
        ;;
    smoke|screen-b0|screen|resume-b0|resume|cv-b0|cv|seed-b0|seed)
        indices=$(stage4_python -B run.py stage4-pending --out "$DM_RUN" --cache "$DM_CACHE" --stage "$action")
        if [[ -z "$indices" ]]; then
            printf 'No pending jobs for %s.\n' "$action"
            exit 0
        fi
        ;;
    *) printf 'Unknown Stage 4 phase: %s\n' "$action" >&2; exit 2 ;;
esac

mkdir -p "$DM_RUN/logs"
exec 9>"$DM_RUN/submit.lock"
stage4_python -B -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)'
queue=$(squeue --noheader --user "$USER" --partition l40s --format '%j')
if awk '/^dm-stage4-/ {running=1} END {exit !running}' <<< "$queue"; then
    printf 'A Stage 4 phase is already queued. Wait for its completion before resubmitting.\n' >&2
    exit 1
fi

opts=(--parsable --export=ALL --chdir="$DM_PROJECT" --account=cs-433 --qos=academic --partition=l40s
      --gres=gpu:1 --cpus-per-task=4 --mem=20G --job-name="dm-stage4-$action")
case "$action" in
    smoke) stage4_walltime=00:25:00 ;;
    preflight) stage4_walltime=00:45:00 ;;
    *) stage4_walltime=04:00:00 ;;
esac
if [[ -n "$indices" ]]; then
    if [[ "$action" != smoke ]]; then stage4_walltime=02:00:00; fi
    opts+=(--time="$stage4_walltime" --array="$indices%4" --output="$DM_RUN/logs/$action-%A_%a.log")
else
    opts+=(--time="$stage4_walltime" --output="$DM_RUN/logs/$action-%j.log")
fi
sbatch "${opts[@]}" scripts/slurm_stage4.sh "$action"
