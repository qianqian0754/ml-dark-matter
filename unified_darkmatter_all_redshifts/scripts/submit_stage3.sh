#!/usr/bin/env bash
# One smoke allocation, up to four concurrent fold tasks, then CPU aggregation.
set -euo pipefail
: "${DM_PROJECT:?Set DM_PROJECT}"
: "${DM_CACHE:?Set DM_CACHE}"
: "${DM_RUN:?Set DM_RUN}"
: "${DM_SMOKE:?Set DM_SMOKE}"
: "${DM_PYTHON:?Set DM_PYTHON}"
cd "$DM_PROJECT"
tasks=$("$DM_PYTHON" -B run.py stage3-pending --cache "$DM_CACHE" --out "$DM_RUN" --expect formal --require-cuda)
smoke=$("$DM_PYTHON" -B run.py stage3-pending --cache "$DM_CACHE" --out "$DM_SMOKE" --expect smoke --require-cuda)
# Transient submission lock prevents duplicate launches from two shells.
exec 9>"$DM_RUN/submit.lock"
"$DM_PYTHON" -B -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)'
partition=${DM_PARTITION:-l40s}
queue=$(squeue --noheader --user "$USER" --partition "$partition" --format '%F|%j')
if awk -F'|' '$2 ~ /^dm-stage3-/ {found=1} END {exit !found}' <<< "$queue"; then
    printf 'Stage 3 jobs are already queued. Retry after they finish.\n' >&2
    exit 1
fi
active=$(awk -F'|' '$2 ~ /^dm-(benchmark|aggregate|screen)/ && $1 ~ /^[0-9]+$/ {print $1}' <<< "$queue" | sort -u | paste -sd: -)
dependencies=()
if [[ -n "$active" ]]; then
    dependencies=(--dependency="afterany:$active" --kill-on-invalid-dep=yes)
    printf 'Waiting for existing Kuma benchmark or screening jobs %s\n' "$active"
fi
common=(--parsable --export=ALL --account="${DM_ACCOUNT:-cs-433}" --qos="${DM_QOS:-academic}"
        --partition="$partition" --gres=gpu:1 --cpus-per-task=4 --mem="${DM_STAGE3_MEM:-20G}")
mkdir -p "$DM_RUN/logs"
if [[ -n "$tasks" && -n "$smoke" ]]; then
    smoke_id=$(sbatch "${common[@]}" "${dependencies[@]}" --job-name=dm-stage3-smoke \
        --time="${DM_SMOKE_TIME:-00:30:00}" --output="$DM_RUN/logs/smoke-%j.log" scripts/slurm_stage3.sh smoke)
    dependencies=(--dependency="afterok:${smoke_id%%;*}" --kill-on-invalid-dep=yes)
    printf 'BF16 smoke %s\n' "$smoke_id"
fi
if [[ -n "$tasks" ]]; then
    fit_id=$(sbatch "${common[@]}" "${dependencies[@]}" --array="$tasks%4" --job-name=dm-stage3-fit \
        --time="${DM_FIT_TIME:-02:00:00}" --output="$DM_RUN/logs/fit-%A_%a.log" scripts/slurm_stage3.sh fit)
    dependencies=(--dependency="afterok:${fit_id%%;*}" --kill-on-invalid-dep=yes)
    printf 'Stage 3 task array %s (%s)\n' "$fit_id" "$tasks"
fi
aggregate_id=$(sbatch "${common[@]}" "${dependencies[@]}" --job-name=dm-stage3-report \
    --time="${DM_REPORT_TIME:-04:00:00}" --output="$DM_RUN/logs/report-%j.log" scripts/slurm_stage3.sh aggregate)
printf 'Stage 3 aggregation %s\n' "$aggregate_id"
