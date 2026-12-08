# Stage 4 · Learning small-scale SIDM structure

For the frozen run that reached the shared storage quota, use the [verified storage recovery](STAGE4_STORAGE.md). It preserves the run and training checkpoints and uses a separate deployment and output filesystem.

Stage 4 uses the original 834 development snapshot halos across five folds, four redshifts and three cross-sections. The plan verifies the exact existing cohort checksum and fold counts. The training and scoring paths index development rows before reading image data. All primary forecasts use standard inference and the original log-ratio decoding and positivity floor.

## Fixed screening matrix

| Model | Change from B0 | Parameters | Approx. forward MACs per projection |
|---|---|---:|---:|
| B0 | Original U-Net and pixel L1 | 118,163 | 0.280 G |
| F1a / F1b / F1c | Equal blend of pixel L1 and normalized weighted L1. Alpha 4 / 9 / 19 | 118,163 | 0.280 G |
| F2a / F2b / F2c | Gradient / high-pass / gradient and high-pass supervision | 118,163 | 0.280 G |
| F3a / F3b | Independent native-resolution path. F3b adds background and detail supervision | 151,574 | 0.612 G |
| F5a / F5b / F5c | Bounded detail gate and independent detail path. F5b adds final-output supervision and F5c also regularizes the gate around one | 151,649 | 0.613 G |

The MAC estimates count convolutions and separable Gaussian projections. F1 and F2 add training work with the same inference backbone. Per-fold measured training, inference and peak GPU memory go into the run results.

**F4 gate.** The development correspondence audit measured 26.62% CDM–SIDM matching at 3 px, compared with 1.20% at 0 px and 20.20% under the angular null at 3 px. Of the matched peaks, 95.61% had nonzero displacement. The observed-minus-null advantage of **6.42 percentage points** fell below the required 10 points. F4 is excluded from the fixed 12-job matrix. Pooled peak counts treat each projection and cross-section as a separate opportunity and count each CDM peak once per corresponding target. Rates pool these opportunities within each snapshot halo and weight halos equally. The continuous angular null samples angles that satisfy the boundary restriction, preserving the original radius and count.

**Loss units.** F1 weights use local contrast in physical dex. The weighted reduction normalizes each map and cross-section before averaging. F2, F3 and F5 objectives operate on encoded differences. F2 gradient and high-pass errors are equivalent to applying those operators to log-density reconstruction error divided by the training-fold log-density standard deviation. F3 and F5 append only CDM-derived features to the local branch, together with the global branch's outputs. Gates and local density peaks describe projected model outputs and do not establish physical subhalo identity.

**Checkpoint policy.** B0's best Log MAE checkpoint for the same fold, seed and budget fixes the score anchor. The checkpoint search saves every fifth epoch's structure metrics and weights. On 30-to-80 resume, selection re-scores those early snapshots against the final same-fold B0 anchor. Optimization resumes from the atomic latest state, with the original 80-epoch cosine scheduler, optimizer and RNG states. The outputs preserve best Log MAE and eligible best structure checkpoints separately, plus epoch-80 predictions for complete final scoring. Primary HF selection uses the full 100 × 100 square. Outer and other-scale diagnostics are supplementary. Promotion ranks qualifying family leaders by score before considering second variants with similar experimental mechanisms.

## Implementation files

| Area | Files |
|---|---|
| Fixed matrix | `configs/stage4_v1.json` |
| Metrics, loss and models | `dmbench/structure_metrics.py`, `dmbench/structure_losses.py`, `dmbench/structure_models.py` |
| Archive verification and training orchestration | `dmbench/stage4_correspondence.py`, `dmbench/stage4_preflight.py`, `dmbench/stage4.py`, `dmbench/stage4_cli.py`, `dmbench/stage4_environment.py` |
| Figures and report | `dmbench/stage4_plots.py`, `dmbench/stage4_report.py` |
| Shared integration | `dmbench/cli.py`, `dmbench/models.py`, `dmbench/neural.py` |
| Kuma | `scripts/stage4_env.sh`, `scripts/slurm_stage4.sh`, `scripts/submit_stage4.sh` |
| Tests | `tests/test_structure_metrics.py`, `tests/test_structure_losses.py`, `tests/test_structure_models.py`, `tests/test_stage4.py` |

## Local verification

From the project directory, run the existing environment with the repository requirements installed.

~~~sh
python -m unittest discover -s tests -v
python run.py stage4-plan --help
python run.py stage4-run --help
for stage4_script in scripts/stage4_env.sh scripts/slurm_stage4.sh scripts/submit_stage4.sh; do
  bash -n "$stage4_script" || exit
done
~~~

A normal Stage 4 CPU smoke uses 12 complete development halo triplets for training and four for validation. Each variant runs four batches. CUDA smoke keeps the full training cache and uses the same small validation subset. Scope a CPU smoke plan to a separate run directory if using the original cache locally.

In this workspace, the exact development row ids came from the archived five-fold validation markers. A temporary development mirror was verified against the archived fold-0 CDM/SIDM arrays. All 12 real-data CPU smokes ran four batches. The archived fold-0 reference checkpoint replay reproduces a Log MAE of 0.07544 dex. Its peak F1 was 0.00019. At beta 1, copied CDM detail raises F1 to 0.14199, while HF density MAE rises from 0.03218 to 0.04410 dex and structure skill falls from 0.35768 to 0.17013. This is preliminary evidence that peak counts and paired detail fidelity rank predictions differently. The local reference replay covers fold 0. The full Kuma preflight reads the saved five-fold standard predictions, checks their exact validation row order, and evaluates all five beta values. It replays archived reference checkpoints on the original inference backend to distinguish changes in image handling from CPU/GPU roundoff.

## Deploy from the Mac

Run from the project directory. The Stage 4 source directory is separate from the pinned benchmark and Stage 3 deployments. Those deployments still enforce their original source hashes. Stage 4 reads their completed artifacts and validates their recorded protocols without replaying their old plans using the new code.

~~~sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4'
rsync -rt --exclude='__pycache__/' --exclude='*.pyc' \
  dmbench configs scripts protocol tests run.py requirements.txt STAGE4.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4/
ssh kuma.hpc.epfl.ch
~~~

On Kuma, use the existing virtual environment and cache. The dataset path is /work/cs-433/qili/data/bahamas_matched.pkl. Stage 4 requires the existing cache at /work/cs-433/qili/dm_screening/cache_all and never prepares a new split.

~~~sh
cd /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4
source scripts/stage4_env.sh
stage4_python -B run.py stage4-plan --cache "$DM_CACHE" --out "$DM_RUN"
cat "$DM_RUN/screening_matrix.csv"
bash scripts/submit_stage4.sh preflight
~~~

The wrapper clears inherited Python paths, loads Kuma's tested GCC 13.2.0 and Python 3.11.7 modules together with NumPy 1.26.4, SciPy 1.13.0 and scikit-learn 1.4.2, and prepends the existing virtual environment's package directory. This preserves the venv PyTorch ahead of the system stack. Every GPU job checks executable, PyTorch version and package location, CUDA, L40S sm_89, native BF16, and a real convolution forward and backward pass before doing work. The submitted arrays use account cs-433, QoS academic, partition l40s, one GPU, four CPU cores, 20 GB of host memory, two hours of initial training walltime and at most four concurrent jobs.

## Execution and recovery

Run each command after its prerequisite phase completes. The wrapper checks the queue and rejects a training phase if its prerequisite outputs are missing. Rerunning the same submission skips completed indices. Failed jobs resume from the latest compatible checkpoint. Fold 1–4 stages are skipped if no variant reaches the finalist list.

| Phase | Command | Requires |
|---|---|---|
| Archive, correspondence and inference controls | `bash scripts/submit_stage4.sh preflight` | Frozen Stage 4 plan and original predictions |
| Four-batch GPU smoke array | `bash scripts/submit_stage4.sh smoke` | Completed preflight |
| Matched fold-0 screening control | `bash scripts/submit_stage4.sh screen-b0` | All 12 GPU smokes |
| Eleven fold-0 screening variants | `bash scripts/submit_stage4.sh screen` | 30-epoch B0 |
| Promotion | `bash scripts/submit_stage4.sh promote` | All 30-epoch results |
| Resume fold-0 B0 | `bash scripts/submit_stage4.sh resume-b0` | Promotion record and B0 latest state |
| Resume promoted variants | `bash scripts/submit_stage4.sh resume` | 80-epoch B0 and promoted latest states |
| Select up to three finalists | `bash scripts/submit_stage4.sh finalists` | Resumed jobs |
| Fold 1–4 matched controls | `bash scripts/submit_stage4.sh cv-b0` | Finalist record |
| Fold 1–4 finalist training | `bash scripts/submit_stage4.sh cv` | Matched 80-epoch fold 1–4 controls |
| Final metrics and report | `bash scripts/submit_stage4.sh aggregate` | Finalist results or an empty finalist record |
| Limited seed check | `bash scripts/submit_stage4.sh seed-b0`, then `seed`, then `seed-report` using the same wrapper | Decision names a successful candidate |

Use the following commands for monitoring.

~~~sh
squeue --me --partition=l40s --format='%.18i %.24j %.12T %.12M %R'
sacct -X --user="$USER" --name=dm-stage4-preflight,dm-stage4-smoke,dm-stage4-screen-b0,dm-stage4-screen,dm-stage4-resume-b0,dm-stage4-resume,dm-stage4-cv-b0,dm-stage4-cv,dm-stage4-aggregate --format=JobID,JobName,State,Elapsed,ExitCode
find "$DM_RUN/logs" -maxdepth 1 -name '*.log' -exec tail -n 4 {} +
~~~

The results directory holds the 7-page Stage 4 PDF, screening, correspondence, summary, fold, paired and cost CSVs, decisions, provenance and PNG/PDF figures. The appendix holds sensitivity results, other reference-selected cases, and the optional seed 434 check. Training checkpoints, per-map scores, spectra and component arrays are stored separately in the run. Fold 0 informed selection, and results from folds 1–4 are also reported separately. The paired intervals condition on the trained models.

Synchronize from the Mac after final aggregation.

~~~sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
mkdir -p results/stage4_v1
rsync -rt kuma.hpc.epfl.ch:/work/cs-433/qili/dm_screening/stage4_v1/results/ results/stage4_v1/
open results/stage4_v1/stage4_report.pdf
~~~
