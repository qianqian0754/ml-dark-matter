#!/usr/bin/env bash
# The isolated deployment lives alongside the historical benchmark and Stage 3 copies.
export DM_WORK="${DM_WORK:-/work/cs-433/qili/dm_screening}"
export DM_PROJECT="${DM_PROJECT:-/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4}"
export DM_RUN="${DM_RUN:-$DM_WORK/stage4_v1}"
export DM_CACHE="${DM_CACHE:-$DM_WORK/cache_all}"
export DM_PYTHON="${DM_PYTHON:-$DM_WORK/venv/bin/python}"
export DM_BENCHMARK="${DM_BENCHMARK:-$DM_WORK/benchmark_v1}"
export DM_STAGE3="${DM_STAGE3:-$DM_WORK/stage3_v1}"
unset PYTHONPATH PYTHONHOME
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
module purge
module load gcc/13.2.0 python/3.11.7 py-numpy/1.26.4 py-scipy/1.13.0 py-scikit-learn/1.4.2-openmp
stage4_venv_packages=$("$DM_PYTHON" -E -s -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
# Keep the venv's cu121 PyTorch ahead of system packages while retaining the
# scientific module paths that provide NumPy, SciPy and scikit-learn.
export PYTHONPATH="$stage4_venv_packages${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$(dirname "$DM_PYTHON"):$PATH"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage4_python() {
    "$DM_PYTHON" -s "$@"
}
