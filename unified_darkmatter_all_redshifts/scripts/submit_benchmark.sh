#!/usr/bin/env bash
# Queue missing tasks and a dependent aggregator. Run on the cluster.
set -euo pipefail
: "${DM_PROJECT:?Set DM_PROJECT}"
: "${DM_CACHE:?Set DM_CACHE}"
: "${DM_RUN:?Set DM_RUN}"
: "${DM_PYTHON:?Set DM_PYTHON}"

cd "$DM_PROJECT"
cpu=$("$DM_PYTHON" -B run.py benchmark-pending --cache "$DM_CACHE" --out "$DM_RUN" --lane cpu)
gpu=$("$DM_PYTHON" -B run.py benchmark-pending --cache "$DM_CACHE" --out "$DM_RUN" --lane cuda)
mkdir -p "$DM_RUN/logs"
common=(--parsable --export=ALL --account="${DM_ACCOUNT:-cs-433}" --qos="${DM_QOS:-academic}" --cpus-per-task=4)
gpu_partition=${DM_PARTITION:-l40s}
cpu_partition=${DM_CPU_PARTITION:-$gpu_partition}
deps=()
aggregate_resource=(--partition="$cpu_partition")
case "${DM_CPU_MODE:-kuma}" in
    kuma)
        # Kuma academic QoS requires a GPU reservation even for a CPU computation.
        tasks=$cpu
        if [[ -n "$gpu" ]]; then tasks="${tasks:+$tasks,}$gpu"; fi
        if [[ -n "$tasks" ]]; then
            array_id=$(sbatch "${common[@]}" --partition="$gpu_partition" --array="$tasks%4" --gres=gpu:1 \
                --mem="${DM_KUMA_MEM:-20G}" --time="${DM_KUMA_TIME:-04:00:00}" \
                --output="$DM_RUN/logs/task-%A_%a.log" scripts/slurm_benchmark.sh)
            printf 'Kuma task array %s (%s)\n' "$array_id" "$tasks"
            deps+=("${array_id%%;*}")
        fi
        aggregate_resource=(--partition="$gpu_partition" --gres=gpu:1)
        ;;
    cpu)
        if [[ -n "$cpu" ]]; then
            cpu_id=$(sbatch "${common[@]}" --partition="$cpu_partition" --array="$cpu%${DM_CPU_CONCURRENCY:-2}" \
                --mem="${DM_CPU_MEM:-20G}" --time="${DM_CPU_TIME:-04:00:00}" \
                --output="$DM_RUN/logs/cpu-%A_%a.log" scripts/slurm_benchmark.sh)
            printf 'CPU array %s (%s)\n' "$cpu_id" "$cpu"
            deps+=("${cpu_id%%;*}")
        fi
        if [[ -n "$gpu" ]]; then
            gpu_id=$(sbatch "${common[@]}" --partition="$gpu_partition" --array="$gpu%4" --gres=gpu:1 \
                --mem="${DM_GPU_MEM:-16G}" --time="${DM_GPU_TIME:-01:00:00}" \
                --output="$DM_RUN/logs/gpu-%A_%a.log" scripts/slurm_benchmark.sh)
            printf 'GPU array %s (%s)\n' "$gpu_id" "$gpu"
            deps+=("${gpu_id%%;*}")
        fi
        ;;
    *)
        printf 'DM_CPU_MODE must be kuma or cpu\n' >&2
        exit 2
        ;;
esac
after=()
if (( ${#deps[@]} )); then
    ids=$(IFS=:; echo "${deps[*]}")
    after=(--dependency="afterok:$ids" --kill-on-invalid-dep=yes)
fi
aggregation=$(sbatch "${common[@]}" "${after[@]}" --job-name=dm-aggregate "${aggregate_resource[@]}" \
    --mem="${DM_AGG_MEM:-20G}" --time="${DM_AGG_TIME:-04:00:00}" \
    --output="$DM_RUN/logs/aggregate-%j.log" scripts/slurm_benchmark.sh aggregate)
printf 'Aggregation job %s\n' "$aggregation"
