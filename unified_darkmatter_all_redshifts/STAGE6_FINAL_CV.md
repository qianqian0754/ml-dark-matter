# Stage 6 Final CV

The experiment ID is `stage6_final_cv_v1`. The implementation is isolated in
`dmbench/stage6/final_cv/` and uses the Stage 6 v2.1 model, fit loop, raw loss
functions, optimizer, monitoring logic, and float32 evaluation. The existing
Stage 6 implementations and results are unchanged. The base is commit
`a662d84`. This Final CV operates on development folds only.

## Frozen training and checkpoint policy

| Outer fold | Monitor fold | Fit folds | Fit / monitor / outer projections |
|---|---|---|---|
| 0 | 4 | 1, 2, 3 | 1,503 / 501 / 498 |
| 1 | 0 | 2, 3, 4 | 1,503 / 498 / 501 |
| 2 | 1 | 0, 3, 4 | 1,500 / 501 / 501 |
| 3 | 2 | 0, 1, 4 | 1,500 / 501 / 501 |
| 4 | 3 | 0, 1, 2 | 1,500 / 501 / 501 |

Every projection group contains three views. All fit-only statistics, the
empirical P4 prior and normalization scales are fold-specific. Compatible
Fold 0 parameters use the verified original fit-only statistics and frozen
radial-transfer decision. The baseline cache remains read-only and its map
reader rejects held-out row indices. Forecasting reads the outer CDM channel
only. The benchmark reads outer targets after all forecasts are published.

Formal training uses seed 433, 30 epochs, batch size 16, AdamW with weight
decay 0.0001, clipping at 2, rot4 spatial augmentation, cosine schedules,
and native CUDA BF16 with float32 physical mathematics. Initial and minimum
learning rates are 0.001 / 0.00001, or 0.0001 / 0.000001 for accepted radial
transfer. The fit-matched U-Net and all PADT models use the final epoch for
the primary report. The standalone radial expert uses the minimum monitor
radial ratio MSE checkpoint. Other monitoring checkpoints and histories
remain available. All conditions below go through inference and evaluation.

### Exact configurations

Coefficients are ordered Log MAE, radial MSE, TV, high frequency and total
mass. Input vectors and the global factors below are frozen. The fold
normalization multiplies the effective vector term by term. Standalone
models use their existing unscaled single objectives.

| Group | Model ID | Nominal | Global factor | Effective before P4 scaling |
|---|---|---|---|---|
| A | `radial-expert` | Direct ratio MSE | 1 | Direct ratio MSE |
| A | `matched-unet` | [1, 0, 0, 0, 0] | 1 | [1, 0, 0, 0, 0] |
| A | `padt-fixed` | [1, 0, 0, 0, 0] | 1 | [1, 0, 0, 0, 0] |
| A | `padt-adaptive` | [1, 0, 0, 0, 0] | 1 | [1, 0, 0, 0, 0] |
| A | `padt-radial` | [1, 0.1, 0, 0, 0] | 1 | [1, 0.1, 0, 0, 0] |
| A | `padt-tv-low` | [1, 0.1, 0.1, 0, 0] | 1 | [1, 0.1, 0.1, 0, 0] |
| A | `padt-tv-strong` | [1, 0.1, 0.5, 0, 0] | 1 | [1, 0.1, 0.5, 0, 0] |
| A | `padt-physics` | [1, 0.1, 0.5, 0.1, 0.1] | 1 | [1, 0.1, 0.5, 0.1, 0.1] |
| A | `padt-physics-first` | [0.3, 0.5, 1, 0.5, 0.2] | 1 | [0.3, 0.5, 1, 0.5, 0.2] |
| B | `padt-tv-001` | [1, 0.1, 0.01, 0, 0] | 1 | [1, 0.1, 0.01, 0, 0] |
| B | `padt-tv-0025` | [1, 0.1, 0.025, 0, 0] | 1 | [1, 0.1, 0.025, 0, 0] |
| B | `padt-tv-005` | [1, 0.1, 0.05, 0, 0] | 1 | [1, 0.1, 0.05, 0, 0] |
| C | `padt-balance-05` | [0.5, 0.1, 0.1, 0, 0] | 12/7 | [6/7, 6/35, 6/35, 0, 0] |
| C | `padt-balance-02` | [0.2, 0.1, 0.1, 0, 0] | 3 | [0.6, 0.3, 0.3, 0, 0] |
| C | `padt-balance-01` | [0.1, 0.1, 0.1, 0, 0] | 4 | [0.4, 0.4, 0.4, 0, 0] |
| C | `padt-balance-00` | [0, 0.1, 0.1, 0, 0] | 6 | [0, 0.6, 0.6, 0, 0] |
| D | `padt-tv-low-hf` | [1, 0.1, 0.1, 0.1, 0] | 1 | [1, 0.1, 0.1, 0.1, 0] |
| D | `padt-tv-low-mass` | [1, 0.1, 0.1, 0, 0.1] | 1 | [1, 0.1, 0.1, 0, 0.1] |
| E | `padt-multi-reconstruction` | [1, 0.1, 0.1, 0.1, 0.1] | 1 | [1, 0.1, 0.1, 0.1, 0.1] |
| E | `padt-multi-balanced` | [0.2, 0.1, 0.1, 0.1, 0.1] | 7/3 | [7/15, 7/30, 7/30, 7/30, 7/30] |
| E | `padt-multi-physical` | [0, 0.1, 0.1, 0.1, 0.1] | 7/2 | [0, 0.35, 0.35, 0.35, 0.35] |

PADT-Multi-Physical retains aligned high-frequency supervision. The balance
and multi-objective fixed coefficient sums are 1.2 and 1.4. Actual gradient
contributions are recorded separately. All coefficients are stored at full
precision in `report/loss_coefficients.csv`.

## Archive audit

A read-only Kuma audit verified Random Forest, fixed epoch-80 Original U-Net,
fixed epoch-80 Stage 3 E1, H1 and H2-full forecasts across all five development
folds. It checked native positive linear-density arrays, the forecast and
report hashes, exact row order, and estimator or checkpoint provenance.
H1 uses isolated inner calibration and H2-full uses inner-monitor
checkpoint selection. These archived methods are historical comparators.
The matched U-Net is the controlled architecture reference.

All nine Fold 0 v2.1 checkpoint files and their training receipts verified
against the frozen dataset, fit and monitor rows, source and configuration
hashes, fit statistics, normalization, radial initialization, and horizon.
The radial checkpoint is epoch 6 and the eight spatial checkpoints are
epoch 30. Its accepted radial transfer decision reduced monitor Radial
Change MAE by 9.63% versus P4 in the earlier run. That decision is reused
for the new Fold 0 variants. Twenty existing diagnostic events were verified.
Historical diagnostic events contain Log-to-physical gradient alignment as
recorded by v2.1. Newly computed events contain all ten loss pairs per group.

The verified plan calls for **96 new fits** across the five folds, plus
read-only registration of the nine reused fits. Preflight and the statistics
stage repeat the compatibility checks before use. If an archive no longer
matches, the reuse ledger records the incompatibility and the corresponding
fit can proceed under the frozen protocol. New forecasts always cover the
entire Fold 0 outer set.

## Evaluation and deliverables

- The primary column order is Log MAE, Radial Change MAE, TV Response Error,
  Delta Correlation, Sliced Wasserstein-1, Central Density Reduction Error,
  Enclosed Mass Fraction Error, and Windowed 2D Log-Density Power Spectrum
  Response Error. The first five use the existing Stage 5 evaluator.
- The central mask is `r < 2`. Enclosed fraction uses radii 5, 10 and 20
  divided by mass in the `r < 50` disk. Windowed power uses float64
  mean-centered log density, a separable Hann window, and the three frozen
  frequency bands. Degenerate CDM power produces undefined responses.
- Each channel-level halo metric requires all three projections. An overall
  halo metric requires all three channels. Paired intervals use seed 2026
  and 1,000 resamples from each paired valid halo subset.
- Every forecast archive records row, halo, projection, fold, model,
  checkpoint, channel order and native density. Lossless NPZ writes verify
  exact bytes before atomic publication.
- The report contains the prescribed 13 sections, eight-metric tables,
  270 prediction comparisons in two formats, 12 radial-profile figures,
  six physical-response figures, four loss comparisons and two gradient
  summaries. Exact fit coefficients, per-map metrics and signed
  responses, profiles, contrasts, diagnostic histories, and provenance
  are available as linked files. The signed physical measurements describe
  two-dimensional projected maps.
- Existing v2.1 reference scaling clamps both terms at its epsilon. The
  Final CV verifies the fitted P4 Log MAE is at least epsilon, so the original
  calculation and the specified unclamped numerator coincide.

## Local smoke and validation

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
export PYTHONPATH="/tmp/dm-stage5-cv-deps${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR=/tmp/dm-stage6-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
../.venv/bin/python -B -m unittest discover -s tests -v
bash -n scripts/submit_stage6_final_cv.sh
bash -n scripts/slurm_stage6_final_cv.sh
stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
../.venv/bin/python -B -m dmbench.stage6.final_cv --smoke --phase all \
  --cache "$stage5_smoke/cache" --cv "$stage5_smoke/run" \
  --out results/stage6_final_cv_v1/smoke_verified
open results/stage6_final_cv_v1/smoke_verified/report/index.html
```

The complete suite passed 114 tests. The mocked Slurm graph verified its seven
stages, four-task concurrency limit, dependencies, and the quota and duplicate
submission guards. Re-entering the finished smoke left all receipt hashes
unchanged and reported no pending stages.

The smoke uses one halo per fit fold, one monitor halo, and both original
Stage 5 smoke outer halos per fold. It trains all 105 fold/model assignments
for one epoch. Both zero-Log configurations are included in all five folds.
The 30 development projections across 10 outer halos produce the same figure
coverage and machine-readable outputs as the formal workflow. Repeated
percentile ranks on tiny smoke folds can refer to the same halo. The figures
and report identify this as a smoke run. The verified run produced 105 fit
receipts, 140 fold/model archives for 28 evaluated models, and all 270 map
comparisons in both formats. All ten zero-Log fold/model combinations produced
positive finite densities and received all eight benchmark columns. The run
used 537 MiB, of which 197 MiB was the report bundle.
[Local smoke report](results/stage6_final_cv_v1/smoke_verified/report/index.html)

## Planning estimates

Measured historical Kuma epoch histories total 31 seconds for the radial
expert, 162 seconds for the matched U-Net and 191–201 seconds for each
PADT spatial fit. The 96 new fits are 88 PADT, four matched U-Net and four
radial. Applying those measurements gives about 5.1 GPU-hours for training
and monitor evaluation before startup, I/O, new diagnostics, forecasting and
reporting. Allow **6–9 total reserved GPU-hours** and **2–4 hours elapsed
after resources become available**. The elapsed estimate assumes four
concurrent tasks where the graph allows and accounts for serial stages and
the final report. Queue delays and retry time are additional.

Native uncompressed predictions for all 28 expected models consume about
9.5 GiB at the audited float32/float64 mix. Verified compression retains
every value. Reserve 1 GiB for checkpoints, restart state and diagnostic
files; 3 GiB for tables and publication figures; and additional space for
concurrent temporary archives, retries and logs. The submission script
requires **25 GiB** of personal-home budget on a fresh formal run and
**3 GiB** on a fresh smoke. The observed home quota read 13.7 GiB used out
of 100 GiB at audit time. Submission checks the actual available quota
and the compute preflight verifies free space. Reporting requests the
verified GPU partition allocation and runs the analysis on the CPU.

## Deploy from the Mac

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
kuma=kuma.hpc.epfl.ch
project=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_final_cv
smoke_inputs=/home/qili/stage6_final_cv_smoke_inputs
stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
ssh "$kuma" "mkdir -p '$project' '$smoke_inputs'"
rsync -rt --exclude __pycache__ dmbench configs scripts tests STAGE6_FINAL_CV.md "$kuma:$project/"
rsync -rt --exclude '*.lock' "$stage5_smoke/cache" "$stage5_smoke/run" "$kuma:$smoke_inputs/"
ssh "$kuma"
```

The small smoke copy includes development inputs only. Formal execution reads
the existing dataset and historical artifacts in place.

## Kuma environment and smoke

Run on a Kuma login node. The workers load the same modules and Python
environment as Stage 5 and Stage 6 v2.1.

```bash
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_final_cv
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_PYTHON=/work/cs-433/qili/dm_screening/venv/bin/python
export DM_FINAL_CV_SMOKE=1
export DM_CACHE=/home/qili/stage6_final_cv_smoke_inputs/cache
export DM_FINAL_CV_STAGE5=/home/qili/stage6_final_cv_smoke_inputs/run
export DM_FINAL_CV_RUN=/home/qili/stage6_final_cv_v1_smoke
unset DM_FINAL_CV_REUSE
cd "$DM_PROJECT"
source scripts/stage4_env.sh
/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size auto shome
bash scripts/submit_stage6_final_cv.sh all
squeue --me
```

## Formal preflight and submission

Review the Kuma smoke, then set the strictly separate formal paths. The
following command submits only the preflight job.

```bash
unset DM_FINAL_CV_SMOKE
export DM_CACHE=/work/cs-433/qili/dm_screening/cache_all
export DM_FINAL_CV_STAGE5=/home/qili/dm_screening_stage5_cv/cv_v1
export DM_FINAL_CV_REUSE=/home/qili/stage6_padt_v2_1/fold0
export DM_FINAL_CV_RUN=/home/qili/stage6_final_cv_v1
cd "$DM_PROJECT"
bash scripts/submit_stage6_final_cv.sh preflight
squeue --me
tail -n 40 "$DM_FINAL_CV_RUN"/logs/preflight-*.log
```

After verifying the completed preflight, explicitly submit the formal graph.

```bash
bash scripts/submit_stage6_final_cv.sh all
```

Arrays run one stage at a time with at most four tasks. After preflight,
the graph runs training-only statistics and reuse checks, radial and matched
reference fits, radial transfer publication, adaptive and fixed spatial
fits, outer inference, and the report job. The report job computes the frozen metrics, renders the figures,
and publishes the unified HTML after all required outputs verify. Each
dependency uses `afterok` and invalid-dependency cancellation. Scientific
metrics do not control dependencies.

## Monitoring and resume

```bash
squeue --me -o '%.18i %.32j %.10T %.10M %.30R'
read -r -p 'Slurm job ID: ' final_cv_job_id
sacct -j "$final_cv_job_id" --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
tail -n 40 "$DM_FINAL_CV_RUN"/logs/preflight-*.log
```

Once the original jobs have exited, use the same deployment, environment and
output directory. The submission guard refuses a duplicate active run and
filters verified completed tasks. An incomplete fit restores the last
committed epoch, optimizer, scheduler, and sample order. CUDA replay retains
the existing PyTorch 2.3.1 nondeterministic-backward limitations.

```bash
cd "$DM_PROJECT"
bash scripts/submit_stage6_final_cv.sh all
```

## Download and open the report

From the Mac, use `stage6_final_cv_v1_smoke` as the remote run name for the
Kuma smoke.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
remote=/home/qili/stage6_final_cv_v1
local_run=results/stage6_final_cv_v1/kuma
mkdir -p "$local_run"
rsync -rt kuma.hpc.epfl.ch:"$remote/plan.json" kuma.hpc.epfl.ch:"$remote/report" "$local_run/"
open "$local_run/report/index.html"
```

If local copies of the larger forecast archives are needed:

```bash
rsync -rt --include='/fold[0-4]/' --include='/fold[0-4]/forecast/***' --exclude='*' \
  kuma.hpc.epfl.ch:"$remote/" "$local_run/"
```
