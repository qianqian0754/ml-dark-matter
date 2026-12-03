#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${1:?Usage: bash scripts/run_all_redshifts.sh /path/to/bahamas_matched.pkl [config] [output]}"
CONFIG="${2:-configs/all_redshifts_rot4.json}"
OUTPUT="${3:-results/all_rot4}"
PYTHON="${PYTHON:-python}"
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA is required by this GPU launcher'"
"$PYTHON" -B run.py prepare --data "$DATA" --cache work/cache_all_rot4 --redshift all
"$PYTHON" -B run.py all --cache work/cache_all_rot4 --config "$CONFIG" --out "$OUTPUT"
