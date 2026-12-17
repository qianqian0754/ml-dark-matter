#!/usr/bin/env bash
# Recreate the approved development benchmark, ablations and publication.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 RAW_DATA [OUTPUT_DIR]" >&2
    exit 2
fi

project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
output=${2:-"$project/work"}
python_cmd=${PYTHON:-python}
device=${DEVICE:-cuda}

"$python_cmd" "$project/run.py" prepare-data --data "$1" --out "$output/prepared"
"$python_cmd" "$project/run.py" verify-data --cache "$output/prepared"
"$python_cmd" "$project/run.py" eda --cache "$output/prepared" --out "$output/eda"
"$python_cmd" "$project/run.py" cross-validate --cache "$output/prepared" --device "$device" --out "$output/cv"
"$python_cmd" "$project/run.py" padt-ablation --cache "$output/prepared" --device "$device" --out "$output/ablation"
"$python_cmd" "$project/run.py" publish-development --scores "$output/cv/scores/all" \
    --eda "$output/eda" --cv "$output/cv" --ablation "$output/ablation/comparison" --out "$output/development-paper"
"$python_cmd" "$project/scripts/reproduce_analytical.py" --cache "$output/prepared" --refit \
    --benchmark-scores "$output/cv/scores/all" --out "$output/analytical-investigation"
