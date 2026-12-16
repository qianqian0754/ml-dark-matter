#!/usr/bin/env bash
# Submit only the explicitly requested phase. Run from the Kuma login node.
set -euo pipefail
: "${DM_FINAL_PROJECT:?Path to darkmatter_final}"
: "${DM_FINAL_RUN:?Personal home run root}"
: "${DM_STAGE_ENV:?Existing stage4_env.sh}"
: "${DM_RAW:?Authorized raw BAHAMAS pickle}"
[[ -z "${SLURM_JOB_ID:-}" ]] || { echo 'Submit from the login node.' >&2; exit 2; }
phase=${1:?Choose preflight, rf, parity, parity-numerical, manifest, inference, freeze, score or publication}
after=${2:-}
[[ -z "$after" || "$after" =~ ^[0-9]+$ ]] || { echo 'Optional dependency must be a numeric job ID.' >&2; exit 2; }
DM_FINAL_PROJECT=$(realpath -e "$DM_FINAL_PROJECT")
DM_FINAL_RUN=$(realpath -m "$DM_FINAL_RUN")
export DM_FINAL_PROJECT DM_FINAL_RUN DM_STAGE_ENV DM_RAW
[[ "$DM_FINAL_RUN" == /home/"$USER"/* && "$DM_FINAL_PROJECT" == /home/"$USER"/* &&
   "$DM_FINAL_RUN" != "$DM_FINAL_PROJECT"/* ]] || { echo 'Use disjoint personal home paths.' >&2; exit 2; }
[[ "$(realpath -m "$DM_FINAL_RUN/logs")" == "$DM_FINAL_RUN/logs" ]] || exit 2
case "$phase" in
    preflight) time=00:45:00 ;;
    rf) time=04:00:00 ;;
    parity|parity-numerical|manifest) time=01:00:00 ;;
    inference|score|publication) time=02:00:00 ;;
    freeze) time=00:45:00 ;;
    *) echo "Unknown final execution phase: $phase" >&2; exit 2 ;;
esac
if [[ "$phase" == score && ! -f "$DM_FINAL_RUN/target-authorization/completion.json" ]]; then
    echo 'Scoring requires a completed explicit author authorization.' >&2
    exit 2
fi
budget_gib=20
used=0
if [[ -d "$DM_FINAL_RUN" ]]; then used=$(du -sk "$DM_FINAL_RUN" | awk '{print $1}'); fi
remaining=$((budget_gib*1024*1024-used))
if (( remaining < 1024*1024 )); then remaining=$((1024*1024)); fi
need=$(((remaining+1024*1024-1)/(1024*1024)))
quota=$(LC_ALL=C sausage quotas --unit GiB)
printf '%s\n' "$quota" >&2
# SCITAS reports the personal allocation in a table with decimal commas.
LC_ALL=C awk -F '│' -v user="$USER" -v required="$need" '
    function trim(value) { gsub(/^[[:space:]]+|[[:space:]]+$/, "", value); return value }
    /Storage \[GiB\]/ && /Limit \[GiB\]/ { gib=1 }
    /Last update[[:space:]]*:/ { snapshot=1 }
    {
        for (i=1; i+4<=NF; i++) {
            if (trim($i)!="home" || trim($(i+1))!="USR" || trim($(i+2))!=user) continue
            rows++
            used=trim($(i+3)); limit=trim($(i+4))
            sub(/,/, ".", used); sub(/,/, ".", limit)
            if (used ~ /^[0-9]+([.][0-9]+)?$/ && limit ~ /^[0-9]+([.][0-9]+)?$/ &&
                limit-used>=required) pass=1
        }
    }
    END { exit !(gib && snapshot && rows==1 && pass) }
' <<< "$quota" || { echo "Need a SCITAS personal home quota report with at least $need GiB available." >&2; exit 2; }
mkdir -p "$DM_FINAL_RUN/logs"
exec 9>"$DM_FINAL_RUN/logs/submit.lock"
flock -n 9
tag=$(printf '%s' "$DM_FINAL_RUN" | sha256sum | cut -c1-8)
job_name="dm-final-$tag-$phase"
queued=$(squeue --noheader --user "$USER" --name "$job_name" --format='%i')
[[ -z "$queued" ]] || { echo "Already queued: $queued" >&2; exit 2; }
args=(--parsable --export=ALL --account="${DM_ACCOUNT:-cs-433}" --qos="${DM_QOS:-academic}"
      --partition="${DM_PARTITION:-l40s}" --gres=gpu:1 --cpus-per-task=4 --mem=20G
      --time="$time" --job-name="$job_name" --kill-on-invalid-dep=yes)
log="$phase-%j.log"
if [[ "$phase" == rf || "$phase" == parity || "$phase" == parity-numerical ]]; then
    args+=(--array='0-4%2')
    log="$phase-%A_%a.log"
fi
if [[ -n "$after" ]]; then args+=(--dependency="afterok:$after"); fi
job=$(sbatch "${args[@]}" --output="$DM_FINAL_RUN/logs/$log" \
      "$DM_FINAL_PROJECT/scripts/slurm_final_execution.sh" "$phase" "$remaining")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]] || { echo 'Unexpected sbatch job ID.' >&2; exit 1; }
printf '%s\n' "$job"
