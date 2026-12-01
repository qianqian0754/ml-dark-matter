#!/bin/bash -l
set -euo pipefail
if [[ ${1:-} != --worker ]]; then cd "$(dirname "$0")/.."; fi
source scripts/cluster_common.sh
check_snapshot

if [[ ${1:-} == --worker ]]; then
    [[ -n ${SLURM_ARRAY_TASK_ID:-} && -n ${SLURM_JOB_ID:-} ]] || fail "Training worker requires an allocated array task."
    config=$2
    destination=$3
    load_kuma_modules
    run_id=$(python -B -c 'import sys; from src.experiment_spec import read_spec; print(read_spec(sys.argv[1])["runs"][int(sys.argv[2])]["id"])' \
        "$config" "$SLURM_ARRAY_TASK_ID")
    printf 'Slurm %s task %s on %s\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(hostname)"
    exec python -B -m src.train --config "$config" --run-id "$run_id" --batch-dir "$destination" --execution-log
fi

[[ $# -ge 1 && $# -le 3 ]] || fail "Usage: bash scripts/submit_experiment.sh CONFIG_ID [CONCURRENCY_1_TO_4] [OUTPUT_ID]"
check_id "$1"
config="configs/$1.json"
limit=${2:-4}
[[ "$limit" =~ ^[1-4]$ ]] || fail "Concurrency must be from 1 to 4."
batch=${3:-$1}
check_id "$batch"
snapshot=${PWD##*/}
verified="$KUMA_PROJECT/outputs/cluster-verification/$snapshot/PASSED"
[[ -f "$verified" && "$(head -n 1 "$verified")" == "$(sha256sum SNAPSHOT.sha256 | cut -d' ' -f1)" ]] \
    || fail "Run and check verify_cluster.sh for this snapshot first."
destination="$KUMA_PROJECT/outputs/experiments/$batch"
load_kuma_modules
count=$(python -B -m src.experiment_report prepare "$config" "$destination" --snapshot SNAPSHOT.sha256)
job=$(sbatch --parsable --chdir="$PWD" "${KUMA_SLURM[@]}" --time=02:00:00 --job-name="$batch" --array="0-$((count - 1))%$limit" \
    --output="$destination/logs/slurm-%A_%a.log" "$PWD/scripts/submit_experiment.sh" --worker "$config" "$destination")
printf '%s\n' "$job" > "$destination/logs/slurm_job_id"
printf 'Submitted %s. Results directory: %s\n' "$job" "$destination"
