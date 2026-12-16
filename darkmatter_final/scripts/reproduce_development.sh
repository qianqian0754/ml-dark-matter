#!/usr/bin/env bash
# Reproduce the verified publication from archived development forecasts.
set -euo pipefail
project="$(cd "$(dirname "$0")/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
results="${DM_RESULTS:-$project/results/reproduced}"
export CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
archive_args=()
if [[ -n "${DM_ARCHIVE_ROOT:-}" ]]; then archive_args+=(--archive-root "$DM_ARCHIVE_ROOT"); fi
if [[ -n "${DM_REFERENCE:-}" ]]; then archive_args+=(--reference "$DM_REFERENCE"); fi
"$python_bin" -B "$project/run.py" benchmark --source archived ${archive_args[@]+"${archive_args[@]}"} --out "$results/benchmark"
"$python_bin" -B "$project/run.py" padt-ablation --source archived ${archive_args[@]+"${archive_args[@]}"} --out "$results/padt_ablation"
"$python_bin" -B "$project/run.py" figures --results "$results"
"$python_bin" -B "$project/run.py" report --results "$results"
if [[ -n "${DM_PAPER_OUT:-}" ]]; then
    "$python_bin" -B "$project/run.py" package-paper --results "$results" --out "$DM_PAPER_OUT"
fi
