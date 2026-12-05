# CDM-to-SIDM screening on all redshifts

## What is verified

The local BAHAMAS source matches SHA-256 `f86c16868f4b5e42e0c73c802b1f2961cf3bcf3d476f6d8c7fd2dde8ac0b735c`. It stores 3,594 float64 projections of size 4 × 100 × 100. Channel 0 is CDM plus baryons. Channels 1–3 are the matched SIDM plus baryons maps for cross-sections 0.1, 0.3 and 1.0. All four masks must be true and every pixel finite and strictly positive. Filtering leaves 1,042 snapshot halos and 3,126 projections.

| Redshift | Raw halos | Raw projections | Eligible halos | Eligible projections |
| --- | ---: | ---: | ---: | ---: |
| 0 | 299 | 897 | 265 | 795 |
| 0.125 | 301 | 903 | 263 | 789 |
| 0.25 | 296 | 888 | 261 | 783 |
| 0.375 | 302 | 906 | 253 | 759 |
| Total | 1,198 | 3,594 | 1,042 | 3,126 |

- The seed-433 mass-balanced split groups by `(redshift, match_id)`. Every eligible halo has exactly projections 0, 1 and 2 in one partition. Duplicate source rows and inconsistent halo metadata fail cache validation. There are 208 test halos and 834 development halos. Fold 0 uses 668 training halos and 166 validation halos with 2,004 and 498 projections, respectively.
- `match_id` is snapshot-specific. Nearly all numeric `fof_cdm` values recur across redshifts and the field is not unique by halo in the raw snapshots. `idx_combined_cdm` varies among projections and supplies no documented ancestry. The source supplies no merger-tree IDs or verified cross-redshift links. Both protocols can therefore place physically related snapshots in different partitions.
- Source rows preserve the supplied CDM/SIDM match, channel, projection and pixel ordering. Radius is measured from pixel-array midpoint `(49.5, 49.5)`. The physical center, map orientation, native unit calibration and physical pixel area across snapshots cannot be confirmed from the supplied schema. Maps stay in native projected total-mass values with no recentering or unit conversion. Finite CDM `log10_M200_cdm` is available and consistent across each halo's views. Inference conditioning requires callers to supply this same CDM catalog quantity and redshift.
- Legacy network input is standardized log10 CDM and radius divided by 50, shaped `[B,2,100,100]`. The native SIDM prediction is `[B,3,100,100]`. The reference predicts `(log10(SIDM) − log10(CDM))/training_log10_CDM_std` and reconstructs via `CDM × 10^(output × std)`. Relative and additive target alternatives remain available. The positive evaluation floor is CDM times `1e-6`. All fitted scales and conditioning statistics use training rows.
- The reference U-Net has widths 16/32/64 and **118,163 parameters**. Each block uses two reflect-padded 3 × 3 convolutions and ReLUs. It uses max pooling, bilinear upsampling, concatenated skips and a zero-initialized three-output head. The five-layer CNN has 29,219 parameters. RF uses CDM-only pixel, radius, Gaussian and local statistics with 200 trees, maximum depth 20, minimum leaf 20 and 256 sampled pixels per view.
- The current log-ratio formal config uses pixel L1, AdamW at 0.001, cosine decay to 0.00001 over 80 epochs, weight decay 0.0001, gradient norm clip 2 and batch size 16. Validation runs every epoch with patience 12. Each training view appears at 0°, 90°, 180° and 270° per epoch. Historical z=0 uses one random D4 transform per training map per epoch. Validation and test use the original view. Formal selection uses five development folds and equal-halo log10 MAE across seeds and targets. It refits each seed for its median best CV epoch, then averages seeds in native linear mass space.
- Identity, Gaussian, log-affine, an additive radial function, CNN, RF and U-Net already exist. Legacy `diffusion.py` and `v6_network.py` provide a separate development-only velocity-denoising experiment with seeded draws. Their architecture and objective were outside screening.
- The historical z=0 test summary and CV scores are in `unified-baseline:unified_darkmatter/results/formal/`. On that test, U-Net scored 0.07400 dex log10 MAE, 16.23% MAPE and 7.06 pp radial change MAE. RF led on radial error at 6.13 pp. All-redshift repository artifacts are data checks and synthetic workflow verification. No formal all-redshift RF, CNN or U-Net validation archives, compatible CV checkpoints, official training histories or test maps were located locally. Nearby checkpoints are from different development runs. The historical radial improvement from 7.435 to 6.967 pp on z=0 validation motivates the 0.1 candidate.

## Comparison protocols

**A · Dataset expansion.** Use the historical z=0 manifest, verify the source checksum and reserve its 53 test halos (159 projections). The default all-redshift split puts 38 of those halos in development, including 31 in fold-0 training. The expansion overlay gives both variants the same 43 historical fold-0 validation halos. Training uses either the remaining 169 historical z=0 halos or those halos plus 615 higher-redshift development halos. Both variants use the plain log-ratio reference, rot4, and 2,028 views per epoch (127 attempted updates at batch size 16), so the data expansion receives the same optimizer-step budget. Each epoch samples the expanded variant's views without replacement from a newly shuffled pool. Historical test scoring requires a separate explicit command and locks the chosen epoch and checkpoint pair.

**B · Model improvement.** Use the existing all-redshift cache with fold 0 validation and seed 433. The generated `screen_plan.json` and `partitions.csv` record cohort identity and train, validation and held-out rows. Screening scores validation alone. Protocol A and B reserve different cohorts. Keep their checkpoints, conclusions and selection decisions separate.

| Slurm task | Experiment | Change from reference | Parameters |
| ---: | --- | --- | ---: |
| 0 | Reference | Pixel L1 on the log-ratio target | 118,163 |
| 1 | Radial | Add 0.1 × the mean absolute CDM-relative annular residual | 118,163 |
| 2 | Core | Pixel L1 with weight 10 for radius <5 px and 1 elsewhere | 118,163 |
| 3 | Conditioning | Add constant, independently switchable redshift and CDM log-mass channels | 118,451 |
| 4, follow-up | Wider | Use 32/64/128 channels with the same blocks and objective | 471,331 |

The first four tasks use 8,016 views and 501 attempted updates per epoch. Screening stops at epoch 25 on the original 80-epoch cosine schedule. The screening budget uses a fixed stop for all candidates, with the same best equal-halo validation log10 MAE checkpoint rule. The wider candidate costs about 1.11 G convolution MACs per 100 × 100 forward pass versus 0.280 G for the reference. Conditioning costs about 0.283 G. These are operation counts. The full fold-0 transformed training tensors occupy about 382 MiB for two inputs and 535 MiB for four inputs, before model, optimizer, activations and temporary buffers.

## Diagnostics and selection

**Measured on real fold-0 validation.** Identity produced log10 MAE **0.09685 dex**, MAPE **24.80%**, radial change MAE **7.14 pp** and core relative-change MAE **18.15 pp**. Its mean signed central bias was +4.68, +9.98 and +20.56 pp for SIDM 0.1, 0.3 and 1.0. Copying CDM increasingly overpredicts the core relative to the matched SIDM as the cross-section rises. Identity's zero correction has undefined spatial, angular and normalized cross-power correlations. Its raw L1 skill is zero. Learned-model failure modes, TTA benefit, ensemble weights and any improvement on this cohort remain unmeasured. [Stratified results](../outputs/all-redshift-identity-fold0-20261205/summary.csv) · [Radial profiles](../outputs/all-redshift-identity-fold0-20261205/radial.png) · [Correction and residual maps](../outputs/all-redshift-identity-fold0-20261205/representative.png)

- Diagnostics report per-cross-section results overall, by redshift and by cohort CDM log-mass tercile. Tercile edges use one mass per halo. The radial bands are 0–2, 2–5, 5–15, 15–30 and 30–50 px. Tables include pixel, valid map and contributing halo counts. Map-level metrics are averaged within halo and then across halos. The whole square contributes to global pixel metrics. Radial and angular metrics use the inscribed disk.
- Pixel MAPE uses SIDM truth as denominator. Relative-change errors use CDM as denominator. Radial change uses the ratio of **linear annular means** `100 × (mean(SIDM) − mean(CDM))/mean(CDM)`. Signed central bias uses the predicted-minus-true linear mass sum divided by CDM mass inside 2 px. Enclosed-mass error uses the matched SIDM sum inside each radius. The radial loss uses differentiable, float32 annular reductions on decoded mass with equal annulus, sample and target weights. Native mass scale cancels in the relative residual. The weighted L1 denominator includes all broadcast batch and target elements.
- Correlations use Pearson on pixelwise relative changes after reflect-mode Gaussian smoothing at 0, 1, 2, 4 and 8 px. Angular correlations subtract each filtered field's own mean per 2 px annulus before correlating inside the disk. Correlations with centered RMS below `1e-12 × max(1, maxabs(field))` are undefined. CSVs leave undefined values blank and report the contributing counts.
- FFT uses a separable Hann window after subtracting the window-weighted field mean. With unitary FFT coefficients `A` and `B` and `U=mean(window²)`, shell power is `mean(|A|²)/U`, its ratio is `P_pred/P_true`, and normalized real cross-power is `mean(Re(A·conj(B)))/(U × sqrt(P_true·P_pred))`. For 100 × 100 maps, 0.01 cycles/pixel shells cover 0–0.5 cycles/pixel with DC excluded. Power ratios require true power above `1e-24` and normalized cross-power requires both powers above the threshold. The reported cross-power retains phase-sign information. Ratios and correlations are formed per map before halo aggregation.
- Four-rotation TTA transforms the full input tensor, aligns outputs and applies the normal positive floor to reconstructed members. Log averaging gives the geometric mean of native masses and is equivalent to averaging their decoded log ratios for the same CDM. Linear averaging gives the arithmetic mean. Validation export times each mode after a warm-up and records the same metrics. The global RF/U-Net ensemble tries weights 0, .25, .5, .75 and 1 in a declared space. Its standalone weight choice minimizes validation log10 MAE, with all scientific metrics retained.
- The screening comparison reports reconstruction, radial and core errors, signed and mean-absolute central bias, spatial and angular agreement, raw L1 skill relative to Identity and computational costs. The Pareto table uses smaller errors and larger correlations and skill. A candidate with an undefined objective is flagged and left out of the frontier calculation. Choose any acceptable global reconstruction degradation on validation, then document it before evaluating held-out data. This runbook sets no tolerance.

## EPFL commands

Run from `unified_darkmatter_all_redshifts` in a checkout with these changes. Replace the source, environment and working paths and set your allocation's actual time and memory limits. Partition and account are optional shell inputs. The launcher uses one GPU per task and takes CPU, memory, wall time and log locations from the submission flags.

```bash
export DM_PROJECT="$PWD"
export DM_DATA=/absolute/path/to/bahamas_matched.pkl
export DM_WORK=/absolute/path/to/new/writable/experiment-root
export DM_PYTHON=/absolute/path/to/cuda-environment/bin/python
export DM_CACHE="$DM_WORK/cache_all"
export DM_MEM=16G
export DM_TIME=06:00:00

# Use the cluster's CUDA-compatible Python/PyTorch environment.
"$DM_PYTHON" -m pip install -r requirements.txt
"$DM_PYTHON" -B run.py prepare --data "$DM_DATA" --cache "$DM_CACHE" --redshift all
"$DM_PYTHON" -B run.py verify-cache --cache "$DM_CACHE" --historical

dm_resources=(--cpus-per-task=4 --mem="$DM_MEM" --time="$DM_TIME")
if [[ -n "${DM_PARTITION:-}" ]]; then dm_resources+=(--partition="$DM_PARTITION"); fi
if [[ -n "${DM_ACCOUNT:-}" ]]; then dm_resources+=(--account="$DM_ACCOUNT"); fi
```

Use a short one-GPU allocation for float32 and automatic mixed precision. Both transform the full fold, train four batches per epoch, and validate on two halos. `auto` selects native BF16 when supported or FP16 with scaling. Use task 3 in the second smoke plan if you also want to exercise the larger conditioning cache. The cache falls back to CPU if its tensors exceed the configured fraction of free GPU memory or the allocation fails. Check peak memory and throughput on the same GPU before choosing the common setting for the four jobs. The planned matrix uses float32 and a CPU cache by default.

```bash
for dm_precision in float32 auto; do
  export DM_RUN="$DM_WORK/smoke_$dm_precision"
  "$DM_PYTHON" -B run.py screen-plan --cache "$DM_CACHE" --out "$DM_RUN" \
    --precision "$dm_precision" --gpu-cache --smoke --full-cache-smoke
done

srun "${dm_resources[@]}" --gres=gpu:1 bash -c '
  set -e
  "$DM_PYTHON" -c "import torch; print(torch.cuda.get_device_name()); assert torch.cuda.is_available()"
  for mode in float32 auto; do
    DM_RUN="$DM_WORK/smoke_$mode" DM_JOB=0 bash "$DM_PROJECT/scripts/slurm_screen.sh"
  done
'
```

Plan, submit and monitor the four screening candidates. Use a fresh `DM_RUN` for a different precision, cache choice or validation cadence. `--validation-every 5` is an optional common screening setting. The formal configuration retains validation every epoch.

```bash
export DM_RUN="$DM_WORK/improvement_v1"
"$DM_PYTHON" -B run.py screen-plan --cache "$DM_CACHE" --out "$DM_RUN"
mkdir -p "$DM_RUN/logs"
dm_job_id=$(sbatch --parsable "${dm_resources[@]}" \
  --output="$DM_RUN/logs/screen-%A_%a.log" scripts/slurm_screen.sh)
squeue -j "${dm_job_id%%;*}"
sacct -j "${dm_job_id%%;*}" --format=JobID,State,Elapsed,MaxRSS,ExitCode

"$DM_PYTHON" -B run.py screen-compare --out "$DM_RUN" \
  --destination "$DM_RUN/compare_25"
```

Each task has its own run directory and Slurm log. The epoch directory preserves the validation predictions, summary by redshift and cross-section, curves and best checkpoint. The training directory retains the latest epoch state, including optimizer, schedule and RNG. Resubmit a failed index with `--array` set to its task ID. The last complete epoch is replayable. To continue the radial candidate through epoch 45, use the same plan and environment. Compare the same epoch across candidates when interpreting a budget-controlled comparison.

```bash
# Retry task 2 from its last complete epoch.
sbatch "${dm_resources[@]}" --array=2 \
  --output="$DM_RUN/logs/screen-%A_%a.log" scripts/slurm_screen.sh

# Continue task 1 through absolute epoch 45.
DM_UNTIL=45 sbatch "${dm_resources[@]}" --array=1 \
  --output="$DM_RUN/logs/screen-%A_%a.log" scripts/slurm_screen.sh

# Optional width-only follow-up with the same 25-epoch budget.
sbatch "${dm_resources[@]}" --array=4 \
  --output="$DM_RUN/logs/screen-%A_%a.log" scripts/slurm_screen.sh
"$DM_PYTHON" -B run.py screen-compare --out "$DM_RUN" --include-wider \
  --destination "$DM_RUN/compare_25_with_width"
```

For Protocol A, submit the two variants to a separate run directory. After comparing validation at a common epoch and recording the budget choice, the explicit test command scores the historical z=0 cohort and writes a locked comparison. The last command is reserved for the final historical evaluation.

```bash
export DM_RUN="$DM_WORK/expansion_v1"
"$DM_PYTHON" -B run.py screen-plan --protocol expansion --cache "$DM_CACHE" --out "$DM_RUN"
mkdir -p "$DM_RUN/logs"
sbatch "${dm_resources[@]}" --array=0-1 \
  --output="$DM_RUN/logs/screen-%A_%a.log" scripts/slurm_screen.sh
"$DM_PYTHON" -B run.py screen-compare --out "$DM_RUN" \
  --destination "$DM_RUN/compare_25"
"$DM_PYTHON" -B run.py expansion-test --cache "$DM_CACHE" --out "$DM_RUN" \
  --epoch 25 --destination "$DM_RUN/historical_z0_test"
```

### Retrieve or generate prediction diagnostics

For an existing all-redshift run on the cluster, retrieve its recorded cohort, artifacts and logs using its actual path. Formal test artifacts can be diagnosed descriptively after selection. Use validation artifacts for model development. The existing formal CV runner saves per-map scores and neural checkpoints. It does not save validation map arrays or CV forests. `export-validation` replays compatible neural checkpoints, checks their source row assignments against the fold, then optionally fits the same log-ratio RF on training rows. Omit the CNN checkpoint or RF option if unavailable. Omitting all checkpoints yields the Identity reference. Use the original checkout when resuming a formal run whose protocol pins earlier source hashes.

```bash
# On the machine where you want the artifacts. Set DM_SSH_HOST, DM_REMOTE_RUN
# and DM_LOCAL_ARCHIVE to the actual host and directories.
mkdir -p "$DM_LOCAL_ARCHIVE"
scp -r "$DM_SSH_HOST:$DM_REMOTE_RUN/protocol.json" \
       "$DM_SSH_HOST:$DM_REMOTE_RUN/cv" "$DM_LOCAL_ARCHIVE/"
# If an already locked formal test was evaluated, retrieve its archive and summary.
scp -r "$DM_SSH_HOST:$DM_REMOTE_RUN/test" "$DM_LOCAL_ARCHIVE/"

# On a machine with compatible fold-0 checkpoints, set DM_UNET_CV and DM_CNN_CV
# to their checkpoint.pt paths. Omit --device cuda for CPU replay.
"$DM_PYTHON" -B run.py export-validation --cache "$DM_CACHE" --fold 0 \
  --checkpoint "$DM_UNET_CV" --checkpoint "$DM_CNN_CV" \
  --fit-rf-config configs/all_redshifts_rot4_logratio.json \
  --device cuda --tta log linear --out "$DM_WORK/validation_maps"
dm_val="$DM_WORK/validation_maps/predictions.npz"
"$DM_PYTHON" -B run.py diagnose --predictions "$dm_val" --partition validation \
  --cache "$DM_CACHE" --fold 0 --models identity random_forest cnn unet unet_tta_log unet_tta_linear \
  --out "$DM_WORK/validation_diagnostics"
"$DM_PYTHON" -B run.py ensemble --unet "$dm_val" --rf "$dm_val" --space linear \
  --cache "$DM_CACHE" --fold 0 --out "$DM_WORK/validation_ensemble"

# Descriptive test analysis for an already locked formal all-redshift run.
"$DM_PYTHON" -B run.py diagnose --predictions "$DM_LOCAL_ARCHIVE/test/predictions.npz" \
  --partition test --cache "$DM_CACHE" --out "$DM_WORK/descriptive_test_diagnostics"
```

If checkpoints are missing, the first screening job produces a validation U-Net checkpoint and archive. To generate only CNN fold 0 / seed 433 from the existing formal log-ratio configuration, plan in a fresh directory, check that job 4 is `cnn, fold 0, seed 433` in its `job_matrix.csv`, and run that one job on an allocated GPU.

```bash
"$DM_PYTHON" -B run.py plan --cache "$DM_CACHE" \
  --config configs/all_redshifts_rot4_logratio.json --out "$DM_WORK/fold0_cnn"
"$DM_PYTHON" -B run.py cv --cache "$DM_CACHE" --out "$DM_WORK/fold0_cnn" --job 4
```

## Implementation and verification

| File | Change |
| --- | --- |
| `dmbench/data.py` | Validate cached shapes, row uniqueness, metadata consistency and projection triplets. |
| `dmbench/transforms.py` | Fit train-only physical normalization and append opted-in channels. Old transform payloads remain readable. |
| `dmbench/models.py` | Reuse configurable U-Net widths, support opt-in input channels and batch the original D4 transforms. |
| `dmbench/neural.py` | Add independent core weighting, separately logged radial supervision, rotation inference, precision/cache options, epoch profiling and resumable training. Legacy pixel, validation and checkpoint defaults remain available. |
| `dmbench/pipeline.py` | Pass conditioning metadata to formal inference, and label the test archive and its CDM mass field. |
| `dmbench/metrics.py` | Report undefined values for empty legacy regions in small diagnostic fixtures. |
| `dmbench/diagnostics.py` | Read aligned prediction archives, compute stratified and scale-dependent metrics, render figures, and score RF/U-Net ensembles. |
| `dmbench/screening.py` | Lock cohorts and jobs, save validation artifacts and compare Pareto candidates. Provide validation export and a separate historical test stage. |
| `dmbench/cli.py` | Add cache, screening, diagnostics and conditional prediction commands. |
| `configs/screening_v1.json` | Define the four single-factor hypotheses and wider follow-up. |
| `scripts/slurm_screen.sh` | Run one independent screening task with configurable paths and submission resources. |
| `tests/test_screening.py` | Cover sample alignment, objectives, TTA, old-format weights, resumed replay, expansion isolation and selection. |
| `SCREENING.md` | Document the audit, metrics, protocols and execution commands. |

The local Identity run writes `summary.csv`, `regions.csv`, `radial.csv`, `enclosed.csv`, `correlation.csv`, `power.csv`, `diagnostics.json`, `identity_validation.json`, `radial.png`, `correlation.png`, `power.png` and `representative.png` under the ignored project output directory linked above.

All 22 local unit tests passed, and `bash -n scripts/slurm_screen.sh` passed. Local CPU verification covered the real cache and five smoke variants, including the wider model, as well as the capped full-fold CPU smoke. The continuation test compared resumed and uninterrupted weights exactly. The original five-fold workflow, validation export with TTA, ensemble selection and the historical test command were exercised on synthetic data. The local workstation has no CUDA. BF16/FP16 behavior, resident cache capacity, cluster scheduling, throughput and scientific differences between trained models require the GPU runs.

## After screening

Repeat promising directions across the development folds and seeds before locking a formal model configuration.

- If radial supervision improves annular metrics but angular skill stays low, use the scale curves and residual maps to decide whether a radial–spatial decomposition is worth testing. A stronger radial prior has value only if it leaves fine structure available to the spatial component.
- If error is concentrated near CDM substructures and RF or the simple ensemble adds validation skill, prioritize multi-scale CDM features. If learning curves still improve and width buys validation skill at acceptable cost, extend the wider or residual U-Net comparison.
- If residuals vary consistently by redshift or mass and conditioning improves them, ablate the two CDM metadata channels independently. Confirm that any new physical input is available for inference.
- If high-frequency power is deficient but phase alignment is reasonable, consider a targeted frequency-aware objective. Low normalized cross-power with adequate power suggests a localization problem and gives weak support for a power-only objective.
- Consider stochastic generative modeling if plausible fine structures remain underdetermined after stronger deterministic comparisons. Require calibration and ensemble skill checks in addition to point prediction metrics.
