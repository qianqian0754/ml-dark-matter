#!/bin/bash -l
set -euo pipefail
if [[ ${1:-} != --worker ]]; then cd "$(dirname "$0")/.."; fi
source scripts/cluster_common.sh
check_snapshot

config=configs/E02-performance-fidelity.json
snapshot=${PWD##*/}
check_id "$snapshot"
verification="$KUMA_PROJECT/outputs/cluster-verification/$snapshot"
if [[ ${1:-} == --worker ]]; then
    [[ -n ${SLURM_JOB_ID:-} ]] || fail "Verification worker requires a Slurm allocation."
    shift
    attempt=$1
    shift
    load_kuma_modules
    [[ -L "$KUMA_PROJECT/data" && -L data ]] || fail "Expected the original data directory symlink and its snapshot link."
    [[ "$(readlink -f data/bahamas_matched.pkl)" == "$KUMA_DATASET" ]] || fail "Dataset link resolves to an unexpected path."
    nvidia-smi
    module list
    python -B - <<'PY'
import platform
import matplotlib
import numpy
import torch

print(platform.python_version(), "torch", torch.__version__, "CUDA runtime", torch.version.cuda,
      "numpy", numpy.__version__, "matplotlib", matplotlib.__version__, flush=True)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside the allocation")
x = torch.arange(4, dtype=torch.float32, device="cuda")
assert (x @ x).item() == 14
print("CUDA tensor computation passed", torch.cuda.get_device_name(), flush=True)
PY
    args=()
    if [[ $# == 1 ]]; then args=(--legacy-checkpoint "$1"); else
        echo "Historical E01-A checkpoint absent; verifying checkpoint reload from this smoke run."
    fi
    python -B -m src.train --config "$config" --run-id E02-D --batch-dir "$attempt" \
        --smoke-only "${args[@]}"
    exit 0
fi

[[ $# -le 1 ]] || fail "Usage: bash scripts/verify_cluster.sh [ABSOLUTE_LEGACY_CHECKPOINT_PATH]"
legacy=()
if [[ $# == 1 ]]; then
    [[ "$1" == /* && -f "$1" ]] || fail "Expected a readable absolute path to an archived E01-A seed-433 checkpoint."
    legacy=("$1")
else
    archived="$KUMA_PROJECT/outputs/training/phase4b-fold1-20261126T125116Z/direct-unet-s433/best.pt"
    if [[ -f "$archived" ]]; then legacy=("$archived"); fi
fi
mkdir -p "$verification"
attempt=$(mktemp -d "$verification/attempt-XXXXXXXX")
printf 'Verification log: %s\n' "$attempt/verify.log"
sbatch --wait --parsable --chdir="$PWD" "${KUMA_SLURM[@]}" --time=00:30:00 --job-name=bahamas-verify \
    --output="$attempt/verify.log" "$PWD/scripts/verify_cluster.sh" --worker "$attempt" "${legacy[@]}"
{ sha256sum SNAPSHOT.sha256 | cut -d' ' -f1; printf '%s\n' "$attempt"; } > "$attempt/PASSED"
mv "$attempt/PASSED" "$verification/PASSED"
cat "$attempt/verify.log"
