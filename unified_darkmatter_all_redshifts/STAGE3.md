# Stage 3 architecture experiments

## Evidence and design

The saved fold-0 reference scores are 0.07544 dex log10 MAE, 16.37% MAPE, 0.293 delta correlation and 0.276 delta L1 skill. Its predicted-to-true relative-correction variance ratio is 0.093 at native resolution and 0.095 after 8-pixel Gaussian smoothing. Low and intermediate frequencies account for 82.2% of residual energy. The coarse and non-radial oracles produce 0.05860 and 0.03437 dex, while full linear annular matching gives 0.07964 dex. These validation sensitivities motivate the experiments. [Historical screening](results/stage_01_baselines/screening_fold0.csv) · [Scales](results/stage_02_diagnostics/scales.csv) · [Residual spectrum](results/stage_02_diagnostics/frequency_residual.csv) · [Oracles](results/stage_03_oracles/summary.csv)

| Experiment | Addition relative to the matched control | Inputs | Trainable parameters | Forward MACs, approximate | Fold-0 training cache |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference U-Net | Existing benchmark control | 2 | 118,163 | 0.280 G | 0.40 GB |
| E1 | Residual encoder–decoder, dilated context and global pooling | 2 | 314,843 | 0.716 G | 0.40 GB |
| E2 | E1 with CDM descriptors and catalog metadata | 12 | 317,003 | 0.738 G | 1.20 GB |
| E3 | E1 with three supervised, scale-constrained heads | 2 | 315,161 | 0.727 G | 1.12 GB |
| E4 | E2 with a radial MLP and annulus-projected multi-scale heads | 12 | 326,228 | 0.753 G | 2.16 GB |

MAC estimates include convolutions, linear layers and fixed Gaussian and annular operations. The cache sizes count float32 training inputs and targets before optimizer state or activations. Four-optimizer-step Mac smoke throughput was about 23–24 augmented views/s with all 2,004 fold-0 training maps available. These are functional checks. The full run records training throughput, peak allocated GPU bytes, training and validation time, inference timing and parameter count.

**E1.** The 24/40/64-width backbone uses GroupNorm, SiLU, residual blocks, half- and quarter-resolution grids, and high-resolution skip connections. Two quarter-grid blocks use dilations 1, 2, 3 and 4. An additive pooled-context branch exposes the full image to the decoder. The inputs remain standardized log10 CDM and distance from the array midpoint.

**E2.** The same backbone receives catalog CDM log-mass and redshift, plus eight CDM-image descriptors. They are three smoothed log-density fields (1, 3, 7 px), local variance, gradient magnitude, global mean and standard deviation, and deviation from CDM’s annular log profile. The deviation is zero beyond the inscribed disk. Normalization uses training statistics. D4 rotates the cached feature maps and targets together. The image descriptors change the representation of available pixels. The catalog fields supply separate physical metadata.

**E3.** For q = log10(Y/X), use targets G8(q), G2(q) − G8(q), and q − G2(q). Gaussian filtering uses half-sample reflection and truncation at four standard deviations. The backbone supplies three grids to the heads. Their full-resolution logits pass through the matching low-, band- and high-pass filters before summation. These Gaussian bands have overlapping frequency responses and telescope exactly in the target, up to floating-point rounding.

**E4.** Let A broadcast unweighted 2-pixel annular means inside the disk and be zero in the corners. Write q = Aq + u with u = (I − A)q. The radial MLP predicts Aq using CDM annular means, within-ring variation and global input summaries. Spatial heads learn (I − A)G8(u), (I − A)(G2 − G8)(u), and (I − A)(I − G2)(u). The projection after each Gaussian operation removes annular leakage. Spatial heads own the corners. The radial head learns a log-ratio surface jointly with the spatial heads. Physical radial MAE still uses linear-space annular masses. Aggregation includes an inference ablation with the radial head zeroed.

All four models predict the benchmark’s normalized log ratio. E1/E2 use the existing pixel L1. E3/E4 add **0.25 × the mean component L1**, with each error divided by its fold-training RMS for that band and cross-section. The radial component error uses disk pixels. The denominator floor is 0.001 in encoded units. Filters, projections and component loss arithmetic use float32 during mixed-precision training. Reconstruction remains X × 10^q with the benchmark positivity floor.

## Evaluation and stopping rule

The 834 development halos, 208 held-out halos and five fold assignments are preserved. This stage uses development rows exclusively. The maps are native projected total mass including baryons. Geometry uses pixel distances from the array midpoint. Physical centering and cross-redshift lineage remain unresolved. Training uses seed 433, all four rotations, 80 epochs, AdamW, cosine scheduling and equal-halo validation log MAE for checkpoint selection. The Stage 3 report checks baseline cohort, seed, budget, configuration and exact validation rows before reusing complete five-fold predictions. Fold-0 screening scores stay outside the primary comparison. The report includes raw error, multi-scale correlation, amplitude, head-specific errors, radial and enclosed mass metrics, mass terciles, training curves and paired halo intervals.

The report flags a candidate for review at 3% overall log-MAE improvement, a favorable direction in at least four folds, upper paired log-MAE difference below zero, and better delta correlation and L1 skill. It proposes a 5% deterioration limit for core and radial MAE. These development review criteria and the 0.25 auxiliary weight are predeclared engineering choices. No candidate meeting these criteria is a valid outcome. A single seed and conditional bootstrap intervals support a development decision.

## Kuma commands

The expected five-fold baseline directory and active matching jobs were absent during inspection. If a compatible baseline is already deployed or queued, use its actual path and skip the corresponding setup or launch.

From the Mac, with this project directory as the working directory, deploy separate code directories:

```bash
ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage3'
rsync -rt --exclude='__pycache__/' dmbench configs scripts run.py requirements.txt STAGE3.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage3/

# One-time baseline deployment if needed. This uses the pinned Stage 2 code.
git archive --format=tar 68c74d7:unified_darkmatter_all_redshifts | \
  ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_benchmark_v1 && tar -xf - -C /home/qili/ml-project2/unified_darkmatter_all_redshifts_benchmark_v1'
ssh kuma.hpc.epfl.ch
```

On Kuma:

```bash
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_DATA=/work/cs-433/qili/data/bahamas_matched.pkl
export DM_CACHE="$DM_WORK/cache_all"
export DM_PYTHON="$DM_WORK/venv/bin/python"
export DM_BENCHMARK="$DM_WORK/benchmark_v1"
export DM_BASE_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_benchmark_v1
export DM_STAGE3_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage3

# If the baseline is absent, launch it first from its own checkout.
cd "$DM_BASE_PROJECT"
export DM_PROJECT="$DM_BASE_PROJECT" DM_RUN="$DM_BENCHMARK"
"$DM_PYTHON" -B run.py verify-cache --cache "$DM_CACHE"
"$DM_PYTHON" -B run.py benchmark-plan --cache "$DM_CACHE" --out "$DM_RUN" \
  --reuse-screen "$DM_WORK/improvement_v1"
bash scripts/submit_benchmark.sh

# Plan Stage 3 in new directories.
cd "$DM_STAGE3_PROJECT"
export DM_PROJECT="$DM_STAGE3_PROJECT" DM_RUN="$DM_WORK/stage3_v1" DM_SMOKE="$DM_WORK/stage3_v1_smoke"
"$DM_PYTHON" -B run.py stage3-plan --cache "$DM_CACHE" --out "$DM_RUN"
"$DM_PYTHON" -B run.py stage3-plan --cache "$DM_CACHE" --out "$DM_SMOKE" --smoke
cat "$DM_RUN/matrix.csv"
bash scripts/submit_stage3.sh
```

The launcher defers its first GPU reservation behind active benchmark or screening jobs in the partition. It tests the four models sequentially in one L40S BF16 smoke allocation, gates training on success, and then schedules the 20 tasks in one array capped at four. After training it queues aggregation. Kuma academic QoS requires a GPU reservation for that CPU aggregation job. The smoke retains the full training cache, runs four mini-batches per model and validates on one complete halo per available redshift.

```bash
squeue --me
sacct -X --user="$USER" --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode
ls "$DM_RUN/logs"
"$DM_PYTHON" -B run.py stage3-pending --cache "$DM_CACHE" --out "$DM_RUN"

# After previous Stage 3 jobs finish, resubmit missing work and aggregation.
bash scripts/submit_stage3.sh

# If additional baselines finish later, publish a separate comparison on an allocation.
DM_REPORT_OUT="$DM_RUN/results_full" bash scripts/slurm_stage3.sh aggregate
```

After standard results identify a candidate, run TTA separately after both arrays finish. Replace the example model value with the chosen candidate.

```bash
DM_MODEL=e3 sbatch --export=ALL --account=cs-433 --qos=academic --partition=l40s \
  --gres=gpu:1 --cpus-per-task=4 --mem=20G --time=01:00:00 --job-name=dm-stage3-tta \
  --output="$DM_RUN/logs/tta-%j.log" scripts/slurm_stage3.sh tta
```

## Files, outputs and verification

Training checkpoints and full OOF maps stay under `jobs/`. Standard `results/` contains `research_summary.html`, `summary.csv`, `relative_improvements.csv` when appropriate, `per_halo.csv`, `paired.csv`, `fold_variability.csv`, `training_curves.csv`, `costs.csv`, `decision.json`, `provenance.json` and figures under `examples/`. TTA writes separate summary, paired, cost and report files under `tta_<model>/results/`.

```bash
# From the project directory on the Mac.
bash scripts/sync_results.sh kuma.hpc.epfl.ch /work/cs-433/qili/dm_screening/stage3_v1/results results/stage3_v1
open results/stage3_v1/research_summary.html
# Optional separate report after the E3 TTA job.
bash scripts/sync_results.sh kuma.hpc.epfl.ch /work/cs-433/qili/dm_screening/stage3_v1/tta_e3/results results/stage3_v1_tta_e3
```

Modified `dmbench/models.py`, `dmbench/transforms.py`, `dmbench/neural.py` and `dmbench/cli.py` add opt-in architecture, feature and loss dispatch. Added `dmbench/architectures.py`, `dmbench/architecture_features.py`, `dmbench/stage3.py`, `dmbench/stage3_report.py`, `configs/stage3_v1.json`, `scripts/slurm_stage3.sh`, `scripts/submit_stage3.sh`, `tests/test_stage3.py` and this runbook. The benchmark has its own code copy, configuration and results.

Local verification includes 32 tests, synthetic five-fold training and compatible baseline aggregation, TTA replay, exact interruption/resume for component training, BF16 CPU autocast, and a real-data CPU smoke of all four default networks. The short-run scores are functional checks. CUDA smoke, full 80-epoch training and five-fold learned rankings require the cluster launch.
