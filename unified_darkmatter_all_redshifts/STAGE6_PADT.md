# Stage 6 · PADT-Net

PADT-Net predicts a coarse log-density correction, retains access to the original CDM detail, and uses a learned annular response to reconstruct native positive linear density. The existing [training-free detail sweep](STAGE6.md) and its reports remain available. The new experiment adds the empirical radial comparisons, a standalone adaptive radial expert, and a matched single-fold screen. All inference paths operate on one 100 × 100 CDM map and deterministic pixel coordinates.

## Frozen data roles

The new run uses seed 433 and the original halo-level folds. The physical prior, feature normalization, log-density normalization, objective scaling, and weights are fitted using folds 1–3. Fold 4 is the checkpoint monitor. Fold 0 keeps the exact original Stage 6 split into 83 calibration and 83 assessment halos. The monitor chooses the best radial expert by radial response MSE and each spatial model by Log MAE. Calibration selects at most one spatial variant, before the assessment rows enter its evaluator. The predesignated standalone radial comparison always runs against P4. Held-out rows have no inference or assessment path.

The completed Stage 5 U-Net, H1 and H2-full forecasts appear as archived development comparisons. Their container checksum, completion markers, rows, and Stage 5 protocol are verified before reuse. The U-Net is the same fixed epoch-80 source used in the original detail sweep. PADT-Net starts from fresh weights, since that archived U-Net trained on all four folds outside fold 0, including the new checkpoint-monitor fold. The archived reference therefore had more fit data than the PADT-Net screen.

## Phase A · Empirical annular calibration

For every cross section and each of the 25 annuli, average the linear SIDM-to-CDM annular density ratio over projections within each fit halo, then average equally over fit halos.

```text
R_prior[k,r] = mean_halo mean_projection (P_r(Y[k]) / P_r(X))
factor[k,r] = P_r(X) * R_prior[k,r] / P_r(B[k])
Y_hat[k,p]  = B[k,p] * factor[k,r(p)]      inside the original radial disk
Y_hat[k,p]  = B[k,p]                       outside that disk
```

This reconstruction preserves relative pixel densities within an annulus and sets its linear mean exactly. The disk has radius below 50 pixels, centered on the existing image midpoint with 2-pixel bins. Image corners retain their input to the annular layer. The NumPy path computes the correction in float64. The differentiable path performs the physical calculation in float32, with a numerical test against the prescribed profile. The correction can introduce discontinuities across hard annular boundaries. The report measures mean absolute jumps in the correction's log10 factor across adjacent annuli and at the outer rim. These are correction diagnostics. The report evaluates correspondence separately using the frozen Stage 4 high-pass peak detector, its 0.10-dex threshold and its 2-pixel one-to-one matching rule.

The previous Stage 6 sweep evaluated widths 0.5, 1 and 2 and all five alpha values, preserving the Stage 4 Gaussian boundary rule and blend. Its original selection remains alpha zero. The extension evaluates B0, B1 and P1–P4 without replacing that result. P1 and P3 use one prespecified diagnostic blend at sigma 2 and alpha 0.5. That makes the radial comparisons share the same nonzero detail contribution. P2 uses raw U-Net morphology, P3 uses blended U-Net morphology, and P4 uses CDM morphology. P2, P3 and P4 share exact annular means by construction.

### Verified fold-0 assessment

All rows below are development results from the same 83 assessment halos. The empirical prior was fitted exclusively on 501 fit halos. The local run verified the native fit maps and source forecasts byte for byte against the corresponding Kuma arrays.

| Model | Radial change MAE (pp) | TV response error (pp) | Log MAE (dex) | Signed radial bias (pp) |
|---|---:|---:|---:|---:|
| B0 · Original U-Net | 7.765 | 51.805 | 0.07674 | −5.773 |
| B1 · CDM identity | 7.288 | 5.912 | 0.09796 | +0.322 |
| P1 · CDM detail blend | 7.677 | 38.380 | 0.07964 | −5.383 |
| P2 · U-Net with prior | 6.934 | 49.583 | 0.08320 | +0.227 |
| P3 · Detail blend with prior | 6.934 | 37.109 | 0.08490 | +0.227 |
| P4 · CDM with prior | 6.934 | 5.289 | 0.09786 | +0.227 |

The measured annular seam and rim jumps were 0.0175 and 0.0428 dex for P2 and 0.0012 and 0.0043 dex for P4. B0 remained stronger in paired Log MAE, and P4's delta correlation was only 0.0071. Good TV and radial scores alone leave substantial room for the predicted local changes to disagree with the target. The reports include mass bias, peak matches and false positives so those effects can be checked independently.

[Phase A assessment](results/stage6_padt_v1/fold0_phase_a/phase_a/assessment/index.html) · [Phase A calibration](results/stage6_padt_v1/fold0_phase_a/phase_a/calibration/index.html)

## Phases B and C · Models

The standalone radial expert has 26,571 parameters and uses 104 features. The four 25-bin groups are log annular density, coefficient of variation within an annulus, the backward difference of the log annular means, and the enclosed fraction of disk density. The four global features are the mean, standard deviation, minimum and maximum of log CDM. Each feature is standardized using fit rows only. A 104–128–64–75 SiLU MLP predicts three sets of 25 log deviations. The final linear layer starts at zero, so `R = R_prior × exp(delta)` starts at the empirical prior. The standalone model applies that response directly to CDM morphology and trains against the linear-space MSE of the SIDM-to-CDM ratios. The radial features are rotation-invariant, so the standalone fit uses each projection once per epoch.

The spatial network uses the original two-channel U-Net. The fixed model has 144,734 parameters and the adaptive models have 145,617. Inputs are standardized log CDM and deterministic radius, and the U-Net emits a standardized log correction. In dex, the reconstruction is

```text
x_low = Gaussian_sigma(log10(X))
x_high = log10(X) − x_low
q_low = Gaussian_sigma(U-Net(features) × fit_log_std)
z = x_low + q_low + a(X) × x_high
Y_hat = annular_normalize(10 ** z, X, R_pred)
```

The fixed control uses `a=1`. The adaptive versions use a two-layer full-resolution CNN with 16 hidden channels, SiLU and reflected convolution padding. It sees the same two U-Net input channels plus standardized original high-pass detail. Its three modulation channels are `1 + 0.5 × tanh(logits)`, with zero-initialized final logits. This gives detail multipliers starting at one and bounded in `[0.5, 1.5]`. Both spatial variants initially reconstruct P4 to numerical precision. The U-Net's original pooling is inside the coarse correction path. The high-frequency path retains the input resolution throughout. The radial expert is jointly fitted in each spatial variant, beginning at the same prior. Its standalone fitted weights are used for the standalone comparison.

## Phase D · Training and selection

The objective terms are log-density MAE, annular ratio MSE, benchmark-normalized TV response MAE, high-pass log-density MAE, and absolute relative total density error. TV matches the true CDM-relative response using the existing unitless TV statistic from linear pixels. Constant-CDM examples have undefined TV response and are excluded from that loss term. The mass term compares with SIDM target mass. It never constrains total CDM mass.

For the spatial models, fit-only P4 errors provide reference scales. Each term is multiplied by the fitted log MAE scale divided by its own scale, with a positive floor to handle zeros, then multiplied by its configured weight. The screen uses four spatial fits with identical splits, 30 epochs, AdamW, a cosine schedule and the existing paired four rotations.

| Variant | Detail pathway | Weights on Log MAE, radial, TV, detail, mass |
|---|---|---|
| `fixed` | Fixed at one | 1, 0, 0, 0, 0 |
| `reconstruction` | Adaptive | 1, 0, 0, 0, 0 |
| `radial` | Adaptive | 1, 0.1, 0, 0, 0 |
| `tv` | Adaptive | 1, 0.1, 0.1, 0, 0 |

The losses for local detail and projected mass are implemented, tested and logged, and have zero weight in this limited screen. Any ablation that enables them should be justified by the screening results and use a new frozen run. The radial-only model uses unweighted annular ratio MSE. Every epoch records raw and weighted components, and the calibration report folder includes `optimization.csv` with weighted shares. Atomic checkpoints retain weights, optimizer, scheduler, shuffle state and the best monitor epoch. The stored assessment forecasts use atomic, verified lossless NPZ writes.

The promotion policy is a prespecified engineering rule. A spatial candidate must reduce radial change MAE or TV error by at least 5% relative to B0 without worsening the other, and stay within 1% relative Log MAE, 2% relative sliced W1 and 0.01 absolute delta correlation of B0. Among qualifying candidates, choose the lowest TV error, then radial error, then Log MAE. The full calibration table and accepted candidates are written before assessment opens. These thresholds do not represent statistical significance or authorize five-fold CV.

## Local verification and resource estimate

All 82 repository tests passed, including fit-only statistics, exact annular reconstruction, Stage 5 TV consistency, gradient flow and exact interrupted replay. The implementation smoke uses the existing Stage 5 development smoke forecasts, nine fit halos, two monitor halos, and one halo in each fold-0 evaluation role. It trains the radial expert and all four spatial variants for two epochs, then verifies the full reporting and selection path. The smoke exercised one selected fixed-detail checkpoint and the separately assessed radial expert. In the TV variant’s second smoke epoch, Log MAE accounted for 91.5% of the weighted objective, radial supervision for 4.8%, and TV for 3.7%. These tiny-sample results are implementation evidence. [Smoke calibration](results/stage6_padt_v1/smoke/screen/calibration/index.html) · [Smoke assessment](results/stage6_padt_v1/smoke/screen/assessment/index.html)

The full development screen is five fits over 1,503 fit projections and 501 monitor projections. Each spatial variant has 6,012 augmented views, 376 batches per epoch at batch size 16, and 11,280 updates across 30 epochs. The standalone radial fit uses 94 batches per epoch. Plan for **1–10 GPU minutes** for the radial fit and **10–35 GPU minutes per spatial fit** on L40S, before queue time. These are estimates. The Phase A native-data report took about 20 seconds locally after input verification. Use **20 GiB host RAM** and reserve **2 GiB of personal home quota** for the run, including checkpoint publication and figure generation. The pipeline reads existing caches and archives in place. It does not create augmented data copies. Assessment saves only new selected forecasts and the radial-expert forecast.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
padt_smoke=$(mktemp -d /tmp/dm-padt-smoke.XXXXXX)/run
export PYTHONPATH="/tmp/dm-stage5-cv-deps${PYTHONPATH:+:$PYTHONPATH}"
../.venv/bin/python -B -m unittest discover -s tests -p test_padt.py -v
../.venv/bin/python -B -m dmbench.stage6.padt --smoke \
  --cache "$stage5_smoke/cache" --cv "$stage5_smoke/run" \
  --detail-run results/stage6_v1/smoke --out "$padt_smoke"
open "$padt_smoke/screen/assessment/index.html"
```

Use a completed Stage 5 development smoke and its matching cache if the temporary local paths have been removed. Without `--detail-run`, the original detail sweep runs in a new subdirectory of the PADT-Net output.

## Kuma commands

Deploy from the Mac.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_padt'
rsync -rt --exclude __pycache__ dmbench configs scripts tests STAGE6_PADT.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_padt/
ssh kuma.hpc.epfl.ch
```

Set paths on the login node and check home quota. The optional detail-run setting can point to the already completed Stage 6 sweep on Kuma if present. The Phase A job also verifies native BF16 before the fits.

```bash
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_padt
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_CACHE="$DM_WORK/cache_all"
export DM_PYTHON="$DM_WORK/venv/bin/python"
export DM_PADT_CV=/home/qili/dm_screening_stage5_cv/cv_v1
export DM_PADT_RUN=/home/qili/dm_screening_stage6_padt/fold0_v1
export DM_PADT_LOG=/home/qili/dm_screening_stage6_padt/fold0_logs
unset DM_PADT_SMOKE DM_PADT_DETAIL
cd "$DM_PROJECT"
/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size auto shome
mkdir -p "$DM_PADT_LOG"
```

To run the optional cluster smoke first, use a completed Stage 5 smoke run. Switch the three paths back to the formal values above after review.

```bash
export DM_PADT_SMOKE=1
export DM_PADT_CV=/home/qili/dm_screening_stage5_cv/smoke_v1
export DM_PADT_RUN=/home/qili/dm_screening_stage6_padt/smoke_v1
export DM_PADT_LOG=/home/qili/dm_screening_stage6_padt/smoke_logs
mkdir -p "$DM_PADT_LOG"
```

Queue the selected single-fold run explicitly. The fit array order is `radial-expert fixed reconstruction radial tv`. Outputs are under home and historical sources are read-only. After interrupted jobs have exited, the same commands reuse completed receipts and resume incomplete fits from the latest committed epoch.

```bash
opts=(--parsable --account=cs-433 --qos=academic --partition=l40s --gres=gpu:1
      --cpus-per-task=4 --mem=20G --export=ALL)
phase_a=$(sbatch "${opts[@]}" --time=00:25:00 --output="$DM_PADT_LOG/phase-a-%j.log" \
  scripts/slurm_stage6_padt.sh phase-a)
phase_a=${phase_a%%;*}
fits=$(sbatch "${opts[@]}" --time=01:30:00 --dependency="afterok:$phase_a" --kill-on-invalid-dep=yes \
  --array=0-4%3 --output="$DM_PADT_LOG/fit-%A_%a.log" scripts/slurm_stage6_padt.sh fit)
fits=${fits%%;*}
sbatch "${opts[@]}" --time=00:35:00 --dependency="afterok:$fits" --kill-on-invalid-dep=yes \
  --output="$DM_PADT_LOG/screen-%j.log" scripts/slurm_stage6_padt.sh screen
squeue --me
```

Sync the completed reports from the Mac. Review the single-fold calibration and assessment before considering any further validation.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
mkdir -p results/stage6_padt_v1/kuma_fold0
rsync -rt --exclude '*.lock' kuma.hpc.epfl.ch:/home/qili/dm_screening_stage6_padt/fold0_v1/screen/ \
  results/stage6_padt_v1/kuma_fold0/
open results/stage6_padt_v1/kuma_fold0/assessment/index.html
```
