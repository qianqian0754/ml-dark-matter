#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${1:?Usage: bash scripts/run_formal.sh /path/to/bahamas_matched.pkl}"
PYTHON="${PYTHON:-python}"
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'Formal launcher requires CUDA; use staged commands for intentional CPU execution'"
"$PYTHON" -B run.py prepare --data "$DATA" --cache work/cache_z0
"$PYTHON" -B run.py all --cache work/cache_z0 --config configs/formal.json --out results/formal
