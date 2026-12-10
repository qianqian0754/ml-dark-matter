#!/usr/bin/env bash
# Run on the Kuma login node. The same invocation resumes verified work.
set -euo pipefail
: "${DM_PROJECT:?Set the Final CV deployment path}"
: "${DM_FINAL_CV_RUN:?Set the Final CV output path}"
: "${DM_FINAL_CV_STAGE5:?Set the completed Stage 5 development CV path}"
request=${1:-all}
[[ "$request" == all || "$request" == preflight ]] || { echo 'Use preflight or all.' >&2; exit 2; }
[[ -z "${SLURM_JOB_ID:-}" ]] || { echo 'Submit from the Kuma login node.' >&2; exit 2; }
DM_PROJECT=$(realpath -e "$DM_PROJECT")
DM_FINAL_CV_RUN=$(realpath -m "$DM_FINAL_CV_RUN")
DM_FINAL_CV_STAGE5=$(realpath -e "$DM_FINAL_CV_STAGE5")
DM_CACHE=$(realpath -e "${DM_CACHE:-${DM_WORK:-/work/cs-433/qili/dm_screening}/cache_all}")
export DM_PROJECT DM_FINAL_CV_RUN DM_FINAL_CV_STAGE5 DM_CACHE
if [[ -n "${DM_FINAL_CV_REUSE:-}" ]]; then
    DM_FINAL_CV_REUSE=$(realpath -m "$DM_FINAL_CV_REUSE")
    export DM_FINAL_CV_REUSE
fi
[[ "$DM_FINAL_CV_RUN" == /home/"$USER"/* && "$DM_PROJECT" == /home/"$USER"/* ]] ||
    { echo 'Deploy and write Final CV output under personal home.' >&2; exit 2; }
for input in "$DM_PROJECT" "$DM_CACHE" "$DM_FINAL_CV_STAGE5" "${DM_FINAL_CV_REUSE:-}"; do
    [[ -n "$input" ]] || continue
    if [[ "$DM_FINAL_CV_RUN/" == "$input/"* || "$input/" == "$DM_FINAL_CV_RUN/"* ]]; then
        echo 'The output root must be separate from all historical archives and deployed sources.' >&2
        exit 2
    fi
done
[[ "$(realpath -m "$DM_FINAL_CV_RUN/logs")" == "$DM_FINAL_CV_RUN/logs" ]] ||
    { echo 'Keep the log directory inside the run.' >&2; exit 2; }

# Budget the native lossless prediction archives, optimizer states, reports and temporary publication.
budget_gib=25
if [[ "${DM_FINAL_CV_SMOKE:-0}" == 1 ]]; then budget_gib=3; fi
used=0
if [[ -d "$DM_FINAL_CV_RUN" ]]; then used=$(du -sk "$DM_FINAL_CV_RUN" | awk '{print $1}'); fi
remaining=$((budget_gib*1024*1024-used))
if (( remaining < 1024*1024 )); then remaining=$((1024*1024)); fi
quota_required=$(((remaining+1024*1024-1)/(1024*1024)))
gpfs=/usr/lpp/mmfs/bin/mmlsquota
if ! quota=$("$gpfs" -u "$USER" --block-size 1G shome); then
    echo 'Quota verification requires the Kuma login node.' >&2
    exit 1
fi
printf '%s\n' "$quota"
awk -v target="$quota_required" '$1=="shome" && $2=="USR" && $5-$3-$6>=target {ok=1} END {exit !ok}' <<< "$quota" ||
    { echo "The frozen Final CV run needs $quota_required GiB of remaining personal quota." >&2; exit 1; }
mkdir -p "$DM_FINAL_CV_RUN/logs"
exec 9>"$DM_FINAL_CV_RUN/logs/submit.lock"
flock -n 9
prefix="dm6cv-$(printf '%s' "$DM_FINAL_CV_RUN" | sha256sum | cut -c1-8)-"
queue=$(squeue --noheader --user "$USER" --partition=l40s --format='%128j')
if awk -v p="$prefix" 'index($1,p)==1 {queued=1} END {exit !queued}' <<< "$queue"; then
    echo 'This Final CV run already has active jobs. Resume after they exit.' >&2
    exit 1
fi
cd "$DM_PROJECT"
source scripts/stage4_env.sh

submit() {
    local phase=$1 timeout=$2 dep=${3:-} list=${4:-} id
    local output="$phase-%j.log"
    local options=(--parsable --account=cs-433 --qos=academic --partition=l40s --gres=gpu:1
                   --cpus-per-task=4 --mem=20G --export=ALL --time="$timeout"
                   --job-name="$prefix$phase" --chdir="$DM_PROJECT" --kill-on-invalid-dep=yes)
    if [[ -n "$dep" ]]; then options+=(--dependency="afterok:$dep"); fi
    if [[ -n "$list" ]]; then options+=(--array="$list%4"); output="$phase-%A_%a.log"; fi
    id=$(sbatch "${options[@]}" --output="$DM_FINAL_CV_RUN/logs/$output" scripts/slurm_stage6_final_cv.sh "$phase" "$remaining")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response for $phase" >&2; return 1; }
    printf '%-16s %s\n' "$phase" "$id" >&2
    printf '%s' "$id"
}

if [[ "$request" == preflight ]]; then submit preflight 00:45:00; printf '\n'; exit 0; fi
stages=(statistics reference-fits transfers spatial forecast report)
times=(01:00:00 06:00:00 00:40:00 06:00:00 02:00:00 06:00:00)
lists=()
for phase in "${stages[@]}"; do
    list=$(stage4_python -B -m dmbench.stage6.final_cv --out "$DM_FINAL_CV_RUN" --phase pending --pending-phase "$phase")
    lists+=("$list")
done
if [[ -z "$(printf '%s' "${lists[@]}")" ]]; then
    echo 'All Final CV receipts are complete.'
    exit 0
fi
dependency=$(submit preflight 00:45:00)
for i in "${!stages[@]}"; do
    [[ -n "${lists[i]}" ]] || continue
    if [[ "${stages[i]}" == report ]]; then
        dependency=$(submit "${stages[i]}" "${times[i]}" "$dependency")
    else
        dependency=$(submit "${stages[i]}" "${times[i]}" "$dependency" "${lists[i]}")
    fi
done
