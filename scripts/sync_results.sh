#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster_common.sh

dry=false
checkpoints=false
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --dry-run) dry=true ;;
        --checkpoints) checkpoints=true ;;
        *) fail "Unknown option $1" ;;
    esac
    shift
done
[[ $# -ge 2 && $# -le 3 ]] || fail "Usage: bash scripts/sync_results.sh [--dry-run] [--checkpoints] SSH_LOGIN_ALIAS OUTPUT_ID [LOCAL_OUTPUT_ID]"
host=$1
check_ssh_host "$host"
check_id "$2"
local_id=${3:-$2}
check_id "$local_id"
destination="outputs/experiments/$local_id"
remote="$KUMA_PROJECT/outputs/experiments/$2"
options=(-rt --prune-empty-dirs --ignore-existing)
if $dry; then
    options+=(--dry-run --itemize-changes)
else
    mkdir -p outputs/experiments
    mkdir "$destination"
fi
if $checkpoints; then options+=(--include='/runs/*/best.pt'); fi
rsync "${options[@]}" \
    --include='/metadata.json' --include='/REPORT.md' --include='/results.csv' \
    --include='/figures/*.png' --include='/logs/*.log' --include='/logs/slurm_job_id' \
    --include='/runs/*/run.json' --include='/runs/*/history.json' --include='/runs/*/execution.log' --include='*/' --exclude='*' \
    "$host:$remote/" "$destination/"
