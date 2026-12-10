#!/usr/bin/env bash
# Run on a Kuma login node. The same invocation resumes unfinished work.
set -euo pipefail
: "${DM_PROJECT:?Set the deployed Stage 6 v2 path}"
: "${DM_PADT_RUN:?Set the new Stage 6 v2 output path}"
: "${DM_PADT_CV:?Set the completed Stage 5 run path}"
: "${DM_PADT_PHASE_A:?Set the verified Stage 6 v1 Phase A parent directory}"
request=${1:-all}
DM_PADT_VERSION=${DM_PADT_VERSION:-v2}
export DM_PADT_VERSION
case "$DM_PADT_VERSION" in
    v2) spatial_array=0-5%3 ;;
    v2.1) spatial_array=0-6%3 ;;
    *) echo 'DM_PADT_VERSION must be v2 or v2.1.' >&2; exit 2 ;;
esac
[[ "$request" == all || "$request" == preflight ]] || { echo 'Use preflight or all.' >&2; exit 2; }
[[ -z "${SLURM_JOB_ID:-}" ]] || { echo 'Run submission on the Kuma login node.' >&2; exit 2; }
DM_PROJECT=$(realpath -e "$DM_PROJECT")
DM_PADT_RUN=$(realpath -m "$DM_PADT_RUN")
DM_PADT_CV=$(realpath -e "$DM_PADT_CV")
DM_PADT_PHASE_A=$(realpath -e "$DM_PADT_PHASE_A")
DM_CACHE=$(realpath -e "${DM_CACHE:-${DM_WORK:-/work/cs-433/qili/dm_screening}/cache_all}")
export DM_PROJECT DM_PADT_RUN DM_PADT_CV DM_PADT_PHASE_A DM_CACHE
[[ "$DM_PADT_RUN" == /home/"$USER"/* && "$DM_PROJECT" == /home/"$USER"/* ]] ||
    { echo 'Use a home directory for the deployment and run.' >&2; exit 2; }
if [[ "$DM_PADT_VERSION" == v2.1 && "$DM_PADT_RUN/" != */stage6_padt_v2_1/* ]]; then
    echo 'Use a separate stage6_padt_v2_1 output root.' >&2
    exit 2
fi
for input in "$DM_PROJECT" "$DM_PADT_CV" "$DM_PADT_PHASE_A" "$DM_CACHE"; do
    if [[ "$DM_PADT_RUN/" == "$input/"* || "$input/" == "$DM_PADT_RUN/"* ]]; then
        echo 'Use a run directory separate from the deployment and input archives.' >&2
        exit 2
    fi
done
[[ "$(realpath -m "$DM_PADT_RUN/logs")" == "$DM_PADT_RUN/logs" ]] ||
    { echo 'Keep the log directory inside the run.' >&2; exit 2; }
# This conservative floor includes temporary checkpoint writes and atomic report publication.
remaining=2097152
gpfs=/usr/lpp/mmfs/bin/mmlsquota
if ! quota=$("$gpfs" -u "$USER" --block-size 1G shome); then
    echo 'Run Stage 6 v2 submission on a Kuma login node with GPFS access.' >&2
    exit 1
fi
printf '%s\n' "$quota"
awk '$1=="shome" && $2=="USR" && $5-$3-$6 >= 2 {ok=1} END {exit !ok}' <<< "$quota" ||
    { echo 'Stage 6 v2 requires 2 GiB of remaining personal home quota.' >&2; exit 1; }
mkdir -p "$DM_PADT_RUN/logs"
exec 9>"$DM_PADT_RUN/logs/submit.lock"
flock -n 9
prefix="padt2-$(printf '%s' "$DM_PADT_RUN" | sha256sum | cut -c1-8)-"
queue=$(squeue --noheader --user "$USER" --partition=l40s --format='%128j')
if awk -v p="$prefix" 'index($0,p)==1 {found=1} END {exit !found}' <<< "$queue"; then
    echo 'Jobs for this run are still queued or running. Resume after they exit.' >&2
    exit 1
fi
cd "$DM_PROJECT"

submit() {
    local phase=$1 timeout=$2 dep=${3:-} array=${4:-} id
    local output="$phase-%j.log"
    local options=(--parsable --account=cs-433 --qos=academic --partition=l40s --gres=gpu:1
                   --cpus-per-task=4 --mem=20G --export=ALL --job-name="$prefix$phase"
                   --time="$timeout" --chdir="$DM_PROJECT" --kill-on-invalid-dep=yes)
    if [[ -n "$dep" ]]; then options+=(--dependency="afterok:$dep"); fi
    if [[ -n "$array" ]]; then options+=(--array="$array"); output="$phase-%A_%a.log"; fi
    id=$(sbatch "${options[@]}" --output="$DM_PADT_RUN/logs/$output" scripts/slurm_stage6_padt_v2.sh "$phase" "$remaining")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response for $phase" >&2; return 1; }
    printf '%-12s %s\n' "$phase" "$id" >&2
    printf '%s' "$id"
}

preflight=$(submit preflight 00:25:00)
if [[ "$request" == preflight ]]; then exit 0; fi
radial=$(submit radial 01:00:00 "$preflight")
matched=$(submit matched 02:00:00 "$preflight")
refs=$(submit references 00:25:00 "$radial:$matched")
spatial=$(submit spatial 02:00:00 "$refs" "$spatial_array")
calibration=$(submit calibration 01:30:00 "$spatial")
submit assessment 01:00:00 "$calibration" >/dev/null
