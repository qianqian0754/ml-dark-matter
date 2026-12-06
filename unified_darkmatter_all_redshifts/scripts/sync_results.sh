#!/usr/bin/env bash
# Copy finished, lightweight Kuma artifacts into the Mac results directory.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    printf 'Usage: %s SSH_HOST /absolute/remote/run/results [local_results]\n' "$0" >&2
    exit 2
fi
host=$1
remote=${2%/}
project=$(cd "$(dirname "$0")/.." && pwd)
local_dir=${3:-"$project/results"}
local_dir=${local_dir%/}
if [[ ! "$host" =~ ^[a-zA-Z0-9_.@-]+$ || "$host" == -* || ! "$remote" =~ ^/[a-zA-Z0-9_./-]+$ || -z "$local_dir" ]]; then
    printf 'Use an existing SSH host alias and an absolute cluster path without shell characters.\n' >&2
    exit 2
fi
parent=$(dirname "$local_dir")
mkdir -p "$parent"
temp=$(mktemp -d "$parent/.dm-results.XXXXXX")
trap 'rm -rf -- "$temp"' EXIT
rsync -rt --prune-empty-dirs --max-size=32m \
    --include='*/' --include='*.csv' --include='*.json' --include='*.png' --include='*.svg' \
    --include='*.pdf' --include='*.html' --exclude='*' "$host:$remote/" "$temp/"
test -s "$temp/research_summary.html"
if [[ -e "$local_dir" ]]; then
    backup=$(mktemp -d "$local_dir.previous.XXXXXX")
    rmdir "$backup"
    mv "$local_dir" "$backup"
    if ! mv "$temp" "$local_dir"; then
        mv "$backup" "$local_dir"
        exit 1
    fi
    printf 'Previous results preserved at %s\n' "$backup"
else
    mv "$temp" "$local_dir"
fi
printf 'Open %s/research_summary.html\n' "$local_dir"
