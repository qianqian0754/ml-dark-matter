#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_FINAL_PROJECT:?Path to darkmatter_final}"
: "${DM_FINAL_RUN:?Personal home run root}"
: "${DM_STAGE_ENV:?Existing stage4_env.sh}"
: "${DM_RAW:?Authorized raw BAHAMAS pickle}"
phase=${1:?Missing phase}
budget_kib=${2:?Missing free-space budget}
run=$(realpath -e "$DM_FINAL_RUN")
project=$(realpath -e "$DM_FINAL_PROJECT")
[[ "$run" == /home/"$USER"/* && "$project" == /home/"$USER"/* && "$run" != "$project"/* ]] ||
    { echo 'Deploy to /home and use a separate personal output root.' >&2; exit 2; }
for path in "$run/logs" "$run/rf" "$run/author"; do
    [[ "$(realpath -m "$path")" == "$path" ]] || { echo "Rejecting output symlink: $path" >&2; exit 2; }
done
: "${DM_BUNDLE:=$run/inputs/members}"
: "${DM_SPLIT:=$project/data/frozen_split.npz}"
: "${DM_RF_REFERENCE_ROOT:=/work/cs-433/qili/dm_screening/benchmark_v1}"
source "$DM_STAGE_ENV"
export MPLCONFIGDIR="$run/logs/matplotlib" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
p() { stage4_python -B "$project/run.py" "$@"; }
cache="$run/prepared"
manifest="$run/model-manifest"
manifest_policy=()
if [[ -n "${DM_RF_NUMERICAL_AUTHORIZATION:-}" ]]; then
    manifest="$run/model-manifest-numerical"
    manifest_policy=(--rf-numerical-authorization "$DM_RF_NUMERICAL_AUTHORIZATION")
fi
cdm="$run/cdm-only"
predictions="$run/predictions"
frozen="$run/frozen"
approval="$run/target-authorization"
case "$phase" in
    preflight)
        [[ "$budget_kib" =~ ^[0-9]+$ ]]
        df -Pk "$run" | awk -v required="$budget_kib" 'NR==2 && $4>=required {passed=1} END {exit !passed}'
        [[ -r "$DM_RAW" && -r "$DM_SPLIT" ]]
        stage4_python -B -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda)'
        p prepare-data --data "$DM_RAW" --split-manifest "$DM_SPLIT" --out "$cache"
        p verify-data --cache "$cache"
        p verify-heldout-members --cache "$cache" --bundle "$DM_BUNDLE" --reference-root "$DM_RF_REFERENCE_ROOT"
        ;;
    rf)
        k=${SLURM_ARRAY_TASK_ID:?Expected RF fold array index}
        p rf-recover --cache "$cache" --bundle "$DM_BUNDLE" --fold "$k" --out "$run/rf/fits/fold$k" \
            --authorization refit-frozen-rf-development-only
        ;;
    parity)
        k=${SLURM_ARRAY_TASK_ID:?Expected RF parity fold array index}
        p rf-parity --cache "$cache" --bundle "$DM_BUNDLE" --fold "$k" --fit-dir "$run/rf/fits/fold$k" \
            --out "$run/rf/parity/fold$k" --reference-root "$DM_RF_REFERENCE_ROOT"
        ;;
    parity-numerical)
        k=${SLURM_ARRAY_TASK_ID:?Expected RF parity fold array index}
        : "${DM_RF_NUMERICAL_AUTHORIZATION:?Numerical parity requires an explicit author receipt}"
        p rf-parity --cache "$cache" --bundle "$DM_BUNDLE" --fold "$k" --fit-dir "$run/rf/fits/fold$k" \
            --out "$run/rf/parity-numerical/fold$k" --reference-root "$DM_RF_REFERENCE_ROOT" \
            --policy numerical-equivalence --numerical-authorization "$DM_RF_NUMERICAL_AUTHORIZATION"
        ;;
    manifest)
        p prepare-heldout-manifest --cache "$cache" --bundle "$DM_BUNDLE" --rf "$run/rf" \
            --workspace "$run/author" --out "$manifest" "${manifest_policy[@]}"
        p verify-heldout-manifest --manifest "$manifest" --split "$DM_SPLIT"
        ;;
    inference)
        p verify-heldout-manifest --manifest "$manifest" --split "$DM_SPLIT"
        p extract-heldout-cdm --manifest "$manifest" --split "$DM_SPLIT" --raw "$DM_RAW" \
            --out "$cdm" --authorization extract-cdm-only
        p infer-heldout --manifest "$manifest" --split "$DM_SPLIT" --cdm "$cdm" --out "$predictions" --device cuda
        ;;
    freeze)
        p freeze-heldout --manifest "$manifest" --split "$DM_SPLIT" --cdm "$cdm" \
            --predictions "$predictions" --out "$frozen"
        ;;
    score)
        p score-heldout --manifest "$manifest" --split "$DM_SPLIT" --cdm "$cdm" \
            --predictions "$predictions" --frozen "$frozen" --authorization "$approval" \
            --raw "$DM_RAW" --out "$run/scored"
        ;;
    publication)
        p publish-heldout --scores "$run/scored" --out "$run/publication"
        ;;
    *) echo "Unknown final execution phase: $phase" >&2; exit 2 ;;
esac
