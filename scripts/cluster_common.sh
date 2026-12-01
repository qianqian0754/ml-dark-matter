# Shared names and scheduler settings for the Kuma workflow.
KUMA_PROJECT=/home/qili/ml-project2
KUMA_DATASET=/work/cs-433/qili/data/bahamas_matched.pkl
KUMA_SLURM=(--account=cs-433 --qos=academic --partition=l40s --gres=gpu:1 --cpus-per-task=4 --mem=16G)

fail() { printf '%s\n' "$*" >&2; exit 1; }

check_id() {
    [[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || fail "Invalid ID: $1"
}

check_ssh_host() {
    [[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || fail "Pass the login host or alias from your SSH config."
}

check_snapshot() {
    [[ -f .ready && -f SNAPSHOT.sha256 ]] || fail "Run from a completed Kuma snapshot."
    sha256sum --quiet -c SNAPSHOT.sha256
}

load_kuma_modules() {
    module purge
    module load gcc/13.2.0
    module load openmpi/5.0.3-cuda
    module load py-torch/2.3.1-mpi-openmp-cuda
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/ml-project2-mpl-$SLURM_JOB_ID"
    fi
}
