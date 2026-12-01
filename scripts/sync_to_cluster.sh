#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster_common.sh

dry=false
if [[ ${1:-} == --dry-run ]]; then dry=true; shift; fi
[[ $# == 2 ]] || fail "Usage: bash scripts/sync_to_cluster.sh [--dry-run] SSH_LOGIN_ALIAS SNAPSHOT_ID"
host=$1
check_ssh_host "$host"
check_id "$2"
remote="$KUMA_PROJECT/.snapshots/$2"
files=(
    src/{audit_data,baselines,configured_training,evaluate,experiment_index,experiment_report,experiment_spec,models,preprocessing,split_data,train,training_data,training_report}.py
    scripts/{cluster_common,submit_experiment,verify_cluster}.sh
    configs/*.json outputs/splits/z0_manifest.json outputs/preprocessing/z0_fold1.json
)
for file in "${files[@]}"; do
    [[ -f "$file" && ! -L "$file" ]] || fail "Missing file or unexpected symlink: $file"
done
if $dry; then
    printf 'New snapshot on %s at %s\n' "$host" "$remote"
    printf '  %s\n' "${files[@]}" SOURCE_REVISION SNAPSHOT.sha256
    exit 0
fi

local_stage=$(mktemp -d)
trap 'rm -rf -- "$local_stage"' EXIT
for file in "${files[@]}"; do
    mkdir -p "$local_stage/$(dirname "$file")"
    cp -- "$file" "$local_stage/$file"
done
git rev-parse HEAD > "$local_stage/SOURCE_REVISION"
(cd "$local_stage" && shasum -a 256 "${files[@]}" SOURCE_REVISION > SNAPSHOT.sha256)

# Exclusive mkdir reserves the name. The marker is written only after verification.
ssh "$host" "set -eu; mkdir -p '$KUMA_PROJECT/.snapshots'; mkdir '$remote'"
rsync -ar --ignore-existing "$local_stage/" "$host:$remote/"
ssh "$host" "set -eu; cd '$remote'; sha256sum --quiet -c SNAPSHOT.sha256; ln -s ../../data data; touch .ready"
printf 'Snapshot ready at %s\n' "$remote"
