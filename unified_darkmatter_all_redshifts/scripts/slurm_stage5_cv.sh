#!/usr/bin/env bash
#SBATCH --open-mode=append
set -euo pipefail
: "${DM_PROJECT:?Set the Stage 5 CV deployment path}"
: "${DM_RUN:?Set the Stage 5 CV run path}"
source "$DM_PROJECT/scripts/stage4_env.sh"
cd "$DM_PROJECT"
action=${1:?Specify a Stage 5 CV phase}
args=(--out "$DM_RUN" --cache "$DM_CACHE")
case "$action" in
    preflight)
        mode=${2:?Specify the plan mode}
        case "$mode" in smoke) need=2 ;; final) need=12 ;; cv) need=25 ;; *) exit 2 ;; esac
        if [[ "$mode" == cv ]]; then
            extra=$(stage4_python -B -c 'import json,sys; p=json.load(open(sys.argv[1])); print(4*sum("rf" in f["training"] for f in p["folds"].values()))' "$DM_RUN/plan.json")
            need=$(( need + extra ))
        fi
        gpfs=/usr/lpp/mmfs/bin/mmlsquota
        "$gpfs" -j cs-433 --block-size auto swork
        "$gpfs" -u "$USER" --block-size auto shome
        used_kib=$(du -sk "$DM_RUN" | awk '{print $1}')
        remaining=$(( need*1024*1024 - used_kib ))
        if (( remaining < 1024*1024 )); then remaining=$((1024*1024)); fi
        # GPFS reports integer GiB in this query. Round the requirement up.
        remaining_gib=$(( (remaining + 1024*1024 - 1)/(1024*1024) ))
        run_path=$(cd "$DM_RUN" && pwd -P)
        if [[ "$run_path" == /home/"$USER"/* ]]; then
            quota=$("$gpfs" -u "$USER" --block-size 1G shome)
            quota_filesystem=shome
        elif [[ "$run_path" == /work/cs-433/* ]]; then
            quota=$("$gpfs" -j cs-433 --block-size 1G swork)
            quota_filesystem=swork
        fi
        if [[ -n "${quota_filesystem:-}" ]]; then
            awk -v fs="$quota_filesystem" -v target="$remaining_gib" '$1==fs && $5-$3-$6 >= target {ok=1} END {exit !ok}' <<< "$quota" ||
                { printf 'Allow %s GiB of remaining quota for this run.\n' "$remaining_gib" >&2; exit 1; }
        fi
        df -Pk "$DM_RUN" | awk -v target="$remaining" 'END {exit !($4 >= target)}'
        exec "$DM_PYTHON" -s -B -m dmbench.stage5_cv preflight "${args[@]}"
        ;;
    experts|forests|prepare|refine|forecast)
        index=${SLURM_ARRAY_TASK_ID:?Specify a frozen array task index}
        token=()
        if [[ "$action" == forecast && -n "${DM_HELDOUT_TOKEN:-}" ]]; then token=(--heldout-token "$DM_HELDOUT_TOKEN"); fi
        exec "$DM_PYTHON" -s -B -m dmbench.stage5_cv run "${args[@]}" --phase "$action" --job "$index" "${token[@]}"
        ;;
    report)
        token=()
        if [[ -n "${DM_HELDOUT_TOKEN:-}" ]]; then token=(--heldout-token "$DM_HELDOUT_TOKEN"); fi
        exec "$DM_PYTHON" -s -B -m dmbench.stage5_cv report "${args[@]}" "${token[@]}"
        ;;
    *) printf 'Unknown Stage 5 CV phase %s\n' "$action" >&2; exit 2 ;;
esac
