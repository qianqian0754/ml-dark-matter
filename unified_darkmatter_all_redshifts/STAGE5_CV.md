# Stage 5 formal five-fold physics benchmark

This run uses the frozen all-redshift cache of 3,126 projections from 1,042 snapshot halos. The original five development folds contain 834 halos and 2,502 projections. The independent test partition contains 208 halos and 624 projections. Seed 433, image preprocessing, snapshot-halo grouping, augmentation, losses, optimizers and network architectures carry forward from Stage 5. The only training adjustment is the transport-head initialization described below.

## What runs in each fold

| Model | Source and role |
|---|---|
| CDM identity | Copy the one input map to each of the three output channels. |
| Random Forest | Reuse the image-only standard forecast for the exact original outer fold. If a compatible archive is absent, fit RF on the four outer-training folds. |
| Original U-Net and full-training E1 | Use the exact original four outer-training folds and fixed epoch 80. Replay compatible epoch-80 weights where available. Otherwise fit for the same budget with no validation-driven decisions. |
| Matched E1 and H1 | Hold one original development fold inside outer training for the three inner roles. Fit matched E1 for 80 epochs and RF on the other three folds. Calibrate the frozen pair on the radial calibration role using the original alpha grid. |
| H2-control, H2-transport and H2-full | Fit independently for 30 epochs on the H2-fit role. Choose the best checkpoint on the inner monitor using the existing loss and selection configuration. |

The inner fold is `(outer + 1) % 5`. Grouped assignment within it uses the existing 70% / 15% / remainder split for H2 fit, calibration and monitor. The outer fold contributes its CDM maps for forecasting and its targets for evaluation after fitting. The matching preflight checks exact partition roles, cohort checksum and cache provenance. Every fit and all normalization use training-role data. Each model operates on a single 100 × 100 CDM map.

The previously published neural prediction tables used outer-selected checkpoints. This workflow uses the training state from the prespecified final epoch. The archived trainers used a fixed schedule, disabled early stopping and ran validation with no update to weights, optimizer or schedule. The archive audit checked the exact known plan fingerprints, fit configuration, split, precision, full epoch sequence and scheduler horizon. A replay rebuilds the same unconditioned training transform from the original outer-training rows. For fold-0 U-Net, the archive lineage goes through the verified improvement-run receipts. RF repeats the exact archive keys and assessment rows and uses its existing fitted configuration, preprocessing, rotations and sample count. The plan stores checksums for the selected historical files. A changed pinned artifact fails verification. RF forecasts are consumed in place and are never duplicated in the new prediction archives.

The existing transport gate starts at sigmoid(−12) in the original experiment. The formal plan changes its initial bias to **−7**, preserving sigmoid gating, the operator library, residual branches, losses and optimizer. A check on the same real development fit batch measured initial gate means of about 0.000006 and 0.000911, and approximately 146 times larger initial operator and fusion gradient norms at −7. The initial maximum output perturbation was 0.00033 dex. The original Stage 5 config still uses its original initialization. A source-transition manifest recognizes only the exact legacy and revised source hashes for the two shared files with compatible default behavior.

## The unified benchmark

Each map and cross section has five scores. Projections are averaged within a halo for each cross section and all observations are averaged within the halo for the overall scope. Each halo contributes once to a model's pooled overall result. Undefined observations are excluded from the corresponding mean and paired interval. The tables record effective counts.

- **Radial change MAE (pp)** uses the existing 2-pixel annular geometry and native linear density. It averages `100 × |P_pred − P_true| / P_CDM` over the existing disk.
- **TV response error (pp)** uses `[sum |horizontal differences| + sum |vertical differences|] / sum I`. Differences are between adjacent pixels on the full square, with no wrap or external padding. TV response divides the TV change by CDM TV and multiplies by 100. A zero CDM TV gives an undefined response.
- **Delta correlation** is Pearson correlation between the predicted and true per-pixel relative changes. Constant fields, including CDM identity, give N/A.
- **Sliced W1 (pixels)** normalizes linear maps to unit mass and averages exact 1D Wasserstein-1 distances on eight fixed directions. Each projected bin is spaced by the true distance in pixels for that direction. This is a sliced approximation to spatial Wasserstein distance. On a 100 × 100 controlled map, 1-, 2- and 4-pixel shifts gave 0.637, 1.274 and 2.547 px, smoothing with sigma 1 and 2 gave 0.079 and 0.307 px, and a localized transfer gave 0.056 px. Identity and uniform rescaling gave zero. One thousand comparisons took about 0.14 seconds locally, with the target projections prepared once. The metric complements TV, which was unchanged by these translations.
- **Log MAE (dex)** uses the existing full-square mean absolute base-10 log error.

Paired differences against original U-Net and matched E1 use a 1,000-draw equal-halo bootstrap with a fixed seed and conditional on the fitted fold models. The spatial cases are ranked by the across-projection mean of summed CDM density, then use projection zero at the 10th, 50th and 90th percentiles. The response figure uses the original core definition, radius below 2 pixels. Target radial bands show the halo interquartile spread.

The self-contained `report/index.html` includes the comparison tables, the three requested categories of figures, and changes attributable to the matched comparisons. Separate PNGs and PDFs are in `report/figures/`. CSVs contain per-map, per-halo, overall, cross-section, paired interval, radial profile, physical response and example-selection records. The main benchmarks use the saved inner-selected H2 weights. Their final-epoch weights remain in resumable checkpoints.

## Capacity and cluster deployment

The current Kuma snapshot showed about 8.47 GiB used of 100 GiB in personal home and the shared course work fileset at its 1 TiB limit. Run preflight again when launching. Keep the original cache and prediction archives read-only under `/work` and put new output under `/home`. The expected CV plan reuses five RF archives and ten epoch-80 training states. Required new fits are five matched E1, five matched RF and fifteen H2. Allow roughly 20–40 GPU compute minutes for matched E1 and 45–180 for H2 across tasks, before replay, report generation and queue time. The five matched RF fits use roughly 75–150 CPU minutes across tasks and occupy GPU reservations under the academic workflow.

New CV forecasts total about 3.1 GiB before lossless NPZ compression. The five matched RF forests have a conservative uncompressed bound of about 13 GiB. The run budget is **25 GiB**, including calibration, checkpoints, reports and transient writes, with another 4 GiB per fallback standalone RF fit. The smoke budget is 2 GiB and the separate final-run budget is 12 GiB. New jobs publish arrays atomically and verify their exact contents before commit. Neural training checkpoints commit atomically by epoch. A failed RF fit can be rerun as a unit. Completed RF artifacts are reused.

### Deploy from the Mac

```sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage5_cv'
rsync -rt --exclude __pycache__ dmbench configs scripts tests STAGE5_CV.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage5_cv/
ssh kuma.hpc.epfl.ch
```

### Set the environment and launch the short smoke

```sh
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage5_cv
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_CACHE="$DM_WORK/cache_all"
export DM_PYTHON="$DM_WORK/venv/bin/python"
export DM_BENCHMARK="$DM_WORK/benchmark_v1"
export DM_STAGE3="$DM_WORK/stage3_v1"
export DM5_ROOT=/home/qili/dm_screening_stage5_cv
cd "$DM_PROJECT"
source scripts/stage4_env.sh
/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size auto shome
/usr/lpp/mmfs/bin/mmlsquota -j cs-433 --block-size auto swork

export DM_RUN="$DM5_ROOT/smoke_v1"
stage4_python -B -m dmbench.stage5_cv plan --cache "$DM_CACHE" --out "$DM_RUN" --device cuda --smoke
bash scripts/submit_stage5_cv.sh all
squeue --me
```

The submit command queues preflight first, parallel expert and forest arrays, grouped calibration, matched refinement, forecast generation and the report. Jobs use `cs-433`, `academic` and `l40s`, with one GPU reserved per task. Preflight checks quota, cache, archive alignment when relevant and native BF16 on the existing CUDA environment. The smoke uses two epochs for E1 and H2, a small RF and two assessment halos per fold. Its report is marked as a smoke test. After it completes, inspect `"$DM_RUN/report/index.html"` and probe job states with `sacct`.

### Queue formal cross-validation after reviewing the smoke

```sh
export DM_RUN="$DM5_ROOT/cv_v1"
stage4_python -B -m dmbench.stage5_cv plan --cache "$DM_CACHE" --out "$DM_RUN" --device cuda \
  --benchmark "$DM_BENCHMARK" --stage3 "$DM_STAGE3" --improvement "$DM_WORK/improvement_v1"
bash scripts/submit_stage5_cv.sh all
squeue --me
```

The plan prints model roles, reused archives and fallback tasks before submission. If some tasks fail, let jobs from this plan finish, then rerun the same `all` command. It queues only incomplete tasks. To see missing tasks and accounting records, use these commands in the same shell.

```sh
for phase in experts forests prepare refine forecast; do
  printf '%s ' "$phase"
  stage4_python -B -m dmbench.stage5_cv pending --out "$DM_RUN" --phase "$phase"
done
sacct --starttime today --format=JobID,JobName,State,Elapsed,MaxRSS
```

### Synchronize results to the Mac

```sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
mkdir -p results/stage5_cv_v1/{smoke,cv}
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5_cv/smoke_v1/report/ results/stage5_cv_v1/smoke/
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5_cv/cv_v1/report/ results/stage5_cv_v1/cv/
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5_cv/cv_v1/plan.json results/stage5_cv_v1/cv/
open results/stage5_cv_v1/cv/index.html
```

### Select, refit and evaluate on the independent test

After reviewing CV, run the following on Kuma in the configured Stage 5 environment. Replace the example selection with the models you approve. Allowed identifiers are `identity`, `rf`, `unet`, `e1-full`, `e1-matched`, `h1`, `h2-control`, `h2-transport` and `h2-full`. A completed formal CV report and its verified checksums are required for selection. Separate output directories let you retain alternative selection records.

```sh
export DM_RUN="$DM5_ROOT/final_v1"
stage4_python -B -m dmbench.stage5_cv select --cache "$DM_CACHE" --out "$DM_RUN" \
  --cv "$DM5_ROOT/cv_v1" --device cuda --models unet e1-matched h2-full
bash scripts/submit_stage5_cv.sh fit
squeue --me
```

Standalone neural baselines selected for refitting use the complete development partition and fixed epoch 80. A selected standalone RF uses all development rows. Hybrids preserve the internal splitter by reserving original development fold 1 for H2 fit, radial calibration and the inner monitor. The other four development folds fit the frozen experts. The selected variants share that calibration and train only the required dependencies. `fit` stops before held-out image access.

When refitting completes and the selection is final, run this separate command. An explicit authorization value has to match the frozen plan ID. The evaluation verifies the source CV report again before reading held-out data. Forecasting consumes only the held-out CDM maps. Scoring consumes the held-out targets and applies the same five metrics, three figure categories and halo-level aggregation.

```sh
export DM_HELDOUT_TOKEN=$(stage4_python -B -m dmbench.stage5_cv info --out "$DM_RUN" |
  stage4_python -B -c 'import json,sys; print(json.load(sys.stdin)["protocol_id"])')
bash scripts/submit_stage5_cv.sh evaluate
squeue --me
```

Rerun `fit` to resume a failed refit or `evaluate` to resume a failed test forecast or report. To retrieve the independent assessment after it completes, run on the Mac:

```sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
mkdir -p results/stage5_cv_v1/final
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5_cv/final_v1/report/ results/stage5_cv_v1/final/
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5_cv/final_v1/plan.json results/stage5_cv_v1/final/
open results/stage5_cv_v1/final/index.html
```

## Implementation files

- `dmbench/stage5_cv/` implements frozen roles, historical checks, fit and forecast orchestration, metrics, figures, the HTML report and CLI.
- `configs/stage5_cv_v1.json` fixes the fold rotation, transport bias and uncertainty settings. The existing Stage 5 config supplies architectures and training budgets.
- `dmbench/stage5/train.py` accepts the optional gate-bias setting. `dmbench/stage5/protocol.py` and `configs/stage5_legacy_source_revision.json` verify the source transition for existing Stage 5 plans.
- `scripts/submit_stage5_cv.sh` and `scripts/slurm_stage5_cv.sh` execute and resume the phase graph.
- `tests/test_stage5_cv.py` covers metric compatibility, TV and transport behavior, fold coverage, archive alignment, and the independent test guard.

## Verification before deployment

The local suite passed **72 tests**. A CPU smoke used 90 genuine development projections, assessed 30 projections from 10 halos across all five folds, and produced all nine model rows, all CSVs, and the eleven requested figure panels in both PNG and PDF. The real smoke used shortened fits and no held-out targets. In the five trained transport variants, mean gates were 0.0018–0.0054 and mean absolute transport changes were 0.00009–0.00316 dex. Some individual pixels reached much larger changes. H2-full and H2-control remained close on average in this small run. These observations verify gradient flow and a measurable transport contribution during the smoke.

The archive audit verified five RF sample orders and ten complete epoch-80 neural states against the original development cohort. A synthetic final-selection and refitting run verified that the assessment forecast fails without the authorization token and that a completed selection produces the same benchmark report. A local Slurm command harness verified the dependency graph. The actual CUDA preflight and formal training are still to be run on Kuma.

[Real development smoke report](results/stage5_cv_v1/smoke/index.html) · [Overall smoke metrics](results/stage5_cv_v1/smoke/overall.csv)
