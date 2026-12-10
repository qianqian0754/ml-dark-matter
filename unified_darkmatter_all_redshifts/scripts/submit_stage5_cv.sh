#!/usr/bin/env bash
# Run explicitly on Kuma. Each submission skips already published jobs.
set -euo pipefail
: "${DM_PROJECT:?Set the Stage 5 CV deployment path}"
: "${DM_RUN:?Set the Stage 5 CV run path}"
source "$DM_PROJECT/scripts/stage4_env.sh"
cd "$DM_PROJECT"
request=${1:?Use all, fit, evaluate, preflight, experts, forests, prepare, refine, forecast or report}
read -r mode protocol device < <(stage4_python -B -m dmbench.stage5_cv info --out "$DM_RUN" |
    stage4_python -B -c 'import json,sys; p=json.load(sys.stdin); print(p["mode"],p["protocol_id"],p["device"])')
[[ "$device" == cuda ]] || { printf 'Kuma requires a CUDA Stage 5 CV plan.\n' >&2; exit 2; }
if [[ "$mode" == final ]]; then
    if [[ "$request" == all ]]; then
        printf 'Submit final fit and held-out evaluation separately.\n' >&2
        exit 2
    fi
    case "$request" in
        evaluate|forecast|report)
            [[ "${DM_HELDOUT_TOKEN:-}" == "$protocol" ]] ||
                { printf 'Set DM_HELDOUT_TOKEN to the finalized selection plan ID.\n' >&2; exit 2; }
            ;;
    esac
fi
mkdir -p "$DM_RUN/logs"
exec 9>"$DM_RUN/submit.lock"
stage4_python -B -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)'
prefix="dm5-${protocol:0:8}-"
queue=$(squeue --noheader --user "$USER" --partition l40s --format '%j')
if awk -v prefix="$prefix" 'index($0,prefix)==1 { running=1 } END {exit !running}' <<< "$queue"; then
    printf 'This Stage 5 plan already has jobs queued. Resume after they finish.\n' >&2
    exit 1
fi

submit() {
    local phase=$1 dependency=${2:-} tasks file time_limit id
    local opts=(--parsable --export=ALL --chdir="$DM_PROJECT" --account=cs-433 --qos=academic
                --partition=l40s --gres=gpu:1 --cpus-per-task=4 --mem=20G --job-name="$prefix$phase")
    case "$phase" in
        preflight) time_limit=00:25:00; file="$phase-%j.log" ;;
        report)
            [[ ! -f "$DM_RUN/report/complete.json" ]] || return 0
            time_limit=01:30:00; file="$phase-%j.log"
            ;;
        experts|forests|prepare|refine|forecast)
            tasks=$(stage4_python -B -m dmbench.stage5_cv pending --out "$DM_RUN" --phase "$phase")
            [[ -n "$tasks" ]] || return 0
            time_limit=01:30:00; file="$phase-%A_%a.log"
            opts+=(--array="$tasks%4")
            ;;
        *) printf 'Unknown Stage 5 CV phase %s\n' "$phase" >&2; return 2 ;;
    esac
    if [[ -n "$dependency" ]]; then
        opts+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
    fi
    id=$(sbatch "${opts[@]}" --time="$time_limit" --output="$DM_RUN/logs/$file" \
         scripts/slurm_stage5_cv.sh "$phase" "$mode")
    printf '%s %s\n' "$phase" "$id" >&2
    printf '%s' "${id%%;*}"
}

dependency_ids() {
    local id ids=''
    for id in "$@"; do
        if [[ -n "$id" ]]; then ids="${ids:+$ids:}$id"; fi
    done
    printf '%s' "$ids"
}

case "$request" in
    all|fit)
        ready=$(submit preflight)
        experts=$(submit experts "$ready")
        forests=$(submit forests "$ready")
        ready=$(dependency_ids "$ready" "$experts" "$forests")
        prepared=$(submit prepare "$ready")
        ready=$(dependency_ids "$ready" "$prepared")
        refined=$(submit refine "$ready")
        ready=$(dependency_ids "$ready" "$refined")
        if [[ "$request" == fit ]]; then exit 0; fi
        forecast=$(submit forecast "$ready")
        submit report "$(dependency_ids "$ready" "$forecast")" >/dev/null
        ;;
    evaluate)
        for phase in experts forests prepare refine; do
            pending=$(stage4_python -B -m dmbench.stage5_cv pending --out "$DM_RUN" --phase "$phase")
            [[ -z "$pending" ]] || { printf 'Complete final fitting before running the assessment.\n' >&2; exit 2; }
        done
        ready=$(submit preflight)
        forecast=$(submit forecast "$ready")
        submit report "$(dependency_ids "$ready" "$forecast")" >/dev/null
        ;;
    *) submit "$request"; printf '\n' ;;
esac
