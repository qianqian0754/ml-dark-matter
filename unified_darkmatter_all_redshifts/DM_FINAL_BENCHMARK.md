# Frozen Final Benchmark and Model Selection

The evaluation-only experiment is `dm_final_benchmark_v1`. It reads the
completed `stage6_final_cv_v1` run using the frozen implementation at
`5146dd3633e385195d82244cfff178dd827f20fa`. The source CV plan, archive receipts
and training provenance remain read-only. The evaluator loads saved forecasts
and uses the development-only cache view.

## Archive audit

The required Final CV inventory is 28 models across all five outer folds.
The formal plan and report attest 2,502 projections in 834 snapshot halos.
The evaluator verifies their cohort ID, split and role partitions, report
and forecast checksums, row/halo/projection metadata, cross-section order,
native positive linear-density representation, and selected checkpoint
identity. Historical Stage 5 arrays must match their verified archived
values. Every model must cover all three projections of every retained halo.

The historical Gaussian uses the documented CDM-only sigma-4 smoothing
recipe. Its original completion receipts predate prediction digests, so
the evaluator verifies every archived Gaussian pixel against that fixed
recipe and records the archive checksum. The verified saved values are
used in the revised benchmark. The read-only Kuma audit matched all five
Gaussian archives, covering all 2,502 development projections. The fixed
Gaussian, Identity, and empirical
P4 serve as deterministic baselines.

The historical CNN used the outer-fold targets for checkpoint selection,
with epochs 80, 78, 79, 77 and 80 on folds 0–4. Its forecasts are unavailable
for the revised OOF benchmark. The audit records the exact reason per fold.
Historical RF, U-Net, E1, H1 and H2-full retain their documented training
protocols. The fit-matched U-Net is the controlled reference.

## Metrics and selection

The five primary columns are Log MAE, LF-MAE, HF-MAE, Radial Change
MAE, and Central Density Contrast MAE. Units are dex for the first three
and percentage points for the last two. The two frequency diagnostics use
a float32 sigma-2 Gaussian with radius 8, half-sample reflection, and
float64 spatial accumulation. They evaluate a Gaussian low-pass log
residual and its complementary high-pass residual. The existing Log
MAE, annular bins, and central mask are preserved. Central contrast
error averages the two absolute errors in adjacent signed central
responses calculated within each projection. The adjacent errors
are also available individually in the overall, fold and redshift CSVs.

Each snapshot halo contributes equally through its three matched views.
The first four metrics average the three SIDM cross-sections equally.
Central Contrast MAE is joint across cross-sections. A single matrix
of 1,000 halo resamples with seed 2026 supplies paired differences and
profile confidence intervals. Intervals are conditional on the fitted
models and development cohort.

Best Reconstruction uses the lowest unrounded Log MAE among verified,
reproducible single-map learned models. Ties go to HF, LF, radial,
central contrast and then lexical model ID. Balanced selection uses the
original PADT spatial variants as candidates and Matched U-Net as
reference. It applies the same primary 5% limit to each reconstruction
metric, requires central contrast no worse and radial MAE strictly
better, and requires the paired radial interval upper endpoint below
zero. It removes dominated candidates before minimizing radial MAE,
then central contrast, Log MAE, HF-MAE, LF-MAE and model ID. Sensitivity
uses the frozen 1%, 3% and 5% thresholds. The primary tolerance stays
at 5% and an empty frontier yields `NO_QUALIFIED_MODEL`.

## Local tests and evaluation-only smoke

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
export PYTHONPATH="/tmp/dm-stage5-cv-deps${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR=/tmp/dm-stage6-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
../.venv/bin/python -B -m unittest discover -s tests -p test_final_benchmark.py -v
../.venv/bin/python -B -m unittest discover -s tests -v
bash -n scripts/run_final_benchmark.sh

stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
../.venv/bin/python -B -m dmbench.final_benchmark --smoke \
  --cache "$stage5_smoke/cache" --cv "$stage5_smoke/run" \
  --final-cv results/stage6_final_cv_v1/smoke_verified \
  --out results/dm_final_benchmark_v1/smoke
open results/dm_final_benchmark_v1/smoke/report/index.html
```

The ten focused tests and all 124 regression-suite tests passed. Bash syntax validation and the completed-smoke checksum replay passed.

The smoke reuses the completed reduced-budget Final CV predictions. It
contains 30 matched development projections from ten snapshot halos across
five folds. Only the earlier Final CV experiment produced the forecasts.
All 28 models were scored, yielding 840 projection records and 280 halo
records. Both benchmark tables and the three PNG/PDF figure pairs were
validated along with the supplementary loss ablation. The reduced-data
selection chose Stage 3 E1 for reconstruction and returned
`NO_QUALIFIED_MODEL` for the balanced rule. These are smoke outputs.
[Smoke report](results/dm_final_benchmark_v1/smoke/report/index.html)

## Mac-to-Kuma deployment

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
kuma=kuma.hpc.epfl.ch
bench_project=/home/qili/ml-project2/unified_darkmatter_all_redshifts_final_benchmark
ssh "$kuma" "mkdir -p '$bench_project'"
rsync -rt --exclude __pycache__ dmbench configs scripts tests DM_FINAL_BENCHMARK.md "$kuma:$bench_project/"
ssh "$kuma"
```

## Formal evaluation command on Kuma

Run from the login node. The available Kuma partitions reported GPU
resources at the read-only environment check. The wrapper uses the
existing L40S allocation convention for scheduling and hides CUDA before
Python starts. All benchmark computation runs on the CPU.

```bash
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_final_benchmark
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_PYTHON=/work/cs-433/qili/dm_screening/venv/bin/python
export DM_CACHE=/work/cs-433/qili/dm_screening/cache_all
export DM_BENCHMARK=/work/cs-433/qili/dm_screening/benchmark_v1
export DM_FINAL_CV_RUN=/home/qili/stage6_final_cv_v1
export DM_STAGE5_CV_RUN=/home/qili/dm_screening_stage5_cv/cv_v1
export DM_FINAL_BENCHMARK_OUT=/home/qili/dm_final_benchmark_v1
cd "$DM_PROJECT"
sbatch --output="/home/qili/dm_final_benchmark_v1-%j.log" scripts/run_final_benchmark.sh
squeue --me
```

The evaluator publishes the independent output atomically after every
required table and figure is present. A repeated invocation verifies the
existing result against the same benchmark fingerprint and output digests.

## Output and download

`/home/qili/dm_final_benchmark_v1/report/index.html` contains the seven main
sections, three scientific tables, and three figure pairs. The machine
outputs, selection ledgers, figure case provenance and completion
checksums are linked or stored alongside the report.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
mkdir -p results/dm_final_benchmark_v1/kuma
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_final_benchmark_v1/ results/dm_final_benchmark_v1/kuma/
open results/dm_final_benchmark_v1/kuma/report/index.html
```
