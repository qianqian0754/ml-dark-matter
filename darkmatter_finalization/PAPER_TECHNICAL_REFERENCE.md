# Paper technical reference

## Scientific question and cohort

Predict the change in projected mass density induced by SIDM from a single CDM+baryons image. The model maps one positive native `1 × 100 × 100` projection to three positive density maps in the order SIDM `0.1`, `0.3`, `1.0 cm²/g`, each with baryons. The dataset contains 3,126 complete paired projections from 1,042 **snapshot halos** at redshifts 0, 0.125, 0.25 and 0.375. Complete labels require all four channel masks, finite positive pixels and complete three-view groups. A seed-433 mass-balanced split assigns 834 halos/2,502 views to five-fold development and 208 halos/624 views to a separate internal evaluation partition. Group by `(redshift, match_id)`. Cross-redshift lineage is unknown. Predictor input excludes halo mass, redshift, IDs and other views. [Cohort code](../unified_darkmatter_all_redshifts/dmbench/data.py) · [Field and channel schema](../unified_darkmatter_all_redshifts/dmbench/io.py) · [Split and exposure audit](FINAL_RESULTS_INVENTORY.md#historical-test-exposure)

Earlier CDM/SIDM0.1 exploratory metrics cover all 624 projections in the current held-out split. The older z=0 formal experiment also used 31 of the current held-out halos in its development/refit set and scored another 15 in its test set. Describe the final evaluation as internal to the frozen all-redshift fits. The all-redshift training receipts bind fit and monitor rows to the current development partition. [Exposure evidence and caveat](FINAL_RESULTS_INVENTORY.md#historical-test-exposure)

## Baselines and proposed estimator

| Display name | Paper description | Source |
|---|---|---|
| Identity | Replicate the CDM map across the three SIDM channels, with zero learned parameters | [`classical_predict`](../unified_darkmatter_all_redshifts/dmbench/classical.py) |
| Simple Function | Independently fit a signed additive radial correction per cross-section. Add it to CDM and enforce the CDM-relative `10^-6` density floor | [`fit_simple`, `classical_predict`](../unified_darkmatter_all_redshifts/dmbench/classical.py) |
| Random Forest | Eight image-only pixel features, 200 depth-20 trees with minimum leaf size 20, trained jointly on three standardized log residuals from four rot4 views per fit map and 256 sampled pixels per view | [RF and features](../unified_darkmatter_all_redshifts/dmbench/classical.py) · [Settings](../unified_darkmatter_all_redshifts/configs/all_redshifts_rot4_logratio.json) |
| U-Net | Original widths 16/32/64, fitted standardization and radial coordinate channels, zero-initialized three-channel residual head, **118,163** parameters | [`UNet`](../unified_darkmatter_all_redshifts/dmbench/models.py) · [`MatchedUNet`](../unified_darkmatter_all_redshifts/dmbench/stage6/padt_v2/train.py) |
| PADT-Net | Frozen `padt-radial`, using a radial expert, a log-density U-Net correction, adaptive fine-scale modulation and annular mean constraints. **145,617** parameters | [`PADTNet`](../unified_darkmatter_all_redshifts/dmbench/stage6/padt/model.py) · [`Reconstruction`](../unified_darkmatter_all_redshifts/dmbench/stage6/padt/physics.py) |

The Simple Function uses `P_s = max(X + c_s ln[a_s(r+b_s)]/(r+b_s), 10^-6 X)`. Fit `a_s > 0`, `b_s ∈ [0.05,500]` px and signed `c_s` to the mean annular native SIDM–CDM difference with equal halo and annulus weights. The nonlinear offset is profiled in log space with the other coefficients solved linearly. Evaluate the curve in the full square. The corners extrapolate past the fitted disk. The recorded five-fold fits are near the minimum `b` boundary for each cross-section. [Fitter and boundary conditions](FINAL_MODEL_SPEC.md#simple-function) · [Archived coefficients](FINAL_RESULTS_INVENTORY.md#simple-function-evidence)

Random Forest and Matched U-Net both decode a fit-standardized log residual `u_s` as `max(X × 10^(σ u_s), 10^-6 X)`. RF fits four non-outer folds at its tree/pixel budget. U-Net and PADT fit three non-outer folds and use a distinct monitor fold. Their spatial checkpoints use the fixed final epoch 30. PADT uses additional radial pretraining and a monitor-dependent transfer criterion, so the architecture comparison concerns complete methods with common spatial backbone, fit cohort and horizon. [RF reconstruction](../unified_darkmatter_all_redshifts/dmbench/transforms.py) · [Exact fit roles](FINAL_EXPERIMENT_SPEC.md#frozen-data-and-split)

### PADT-Net architecture diagram specification

Use the left-to-right arrows below as the one main architecture schematic. Show the tensor shapes and training constants in the boxes. Draw a dashed connection for the fit-only prior/standardization and annotate the hard annular output constraint. The dashed inputs are frozen constants at inference, estimated within each fit fold.

```mermaid
flowchart LR
    X["One positive CDM map · 1 × 100 × 100"] --> F["104 image-derived radial and global features"]
    S["Fit-only log and feature statistics · 3 × 25 ratio prior"]
    F --> R["Standardize · MLP 104 → 128 → 64 → 75 · exp and prior"]
    X --> L["log10 density · Gσ low · residual high"]
    L --> U["U-Net 16/32/64 · standardized log and r/50"]
    L --> D["Detail CNN 3 → 16 → 3 · log, radius, high"]
    S -.-> R
    S -.-> U
    S -.-> D
    U --> M["Low + smoothed correction + bounded multiplier × high"]
    D --> M
    L --> M
    M --> E["10^z · positive spatial candidate"]
    X --> A["Hard annular normalization · unchanged outside disk"]
    E --> A
    R --> A
    A --> P["SIDM densities · 3 × 100 × 100 · 0.1, 0.3, 1.0 cm²/g"]
```

Let `ℓ=log10(X)`, `L=G(ℓ)`, `H=ℓ−L`, `G` the reflect sigma-2 pixel Gaussian, and `q_s` the U-Net correction. Then `Z_s=L+G(σq_s)+[1+0.5 tanh(d_s)]H`, where `d_s` is the detail CNN output. Let `B_s=10^Z_s`, `ρ_sk=prior_sk exp(MLP_sk)` and `A_k` denote annular mean. In annulus `k`, the output is `B_s × A_k(X)ρ_sk/A_k(B_s)`. Outside the disk it is `B_s`. The common annular multiplier preserves relative within-ring ratios and enforces the predicted annular mean. The radial expert has 26,571 parameters, U-Net 118,163, and the detail CNN 883. The expert is prior-initialized by a zero final layer, the spatial correction initially vanishes, and the adaptive detail multiplier starts at one. [Forward and inference](FINAL_MODEL_SPEC.md#padt-net-padt-radial)

### Training objective

Train spatial models for 30 epochs with seed 433, batch size 16, rot4, AdamW, gradient norm clip 2 and cosine LR decay. Freeze `[1.0,0.1,0,0,0]` in the order Log MAE, annular radial MSE, TV response, high-frequency error and mass error. Let `r_j = max(mean_fit L_j(P4), 10^-6)`. Joint loss is `L_log + 0.1(r_log/r_rad)L_rad`, using Log MAE in dex and `L_rad = mean((A_k(P−Y)/A_k(X))²)`. This radial loss trains squared annular consistency and the benchmark reports a separate absolute radial metric. Radial pretraining uses fit-only maps with no rotations, direct ratio MSE, and the lowest ratio-MSE monitor checkpoint. Transfer only if monitor radial MAE improves the empirical P4 reference by at least 2%. Reuse the MLP weights with a smaller radial group LR when accepted, jointly optimize all three branches and keep epoch 30. [Training settings and precision](FINAL_MODEL_SPEC.md#exact-training-controls)

## Evaluation and results language

Use Log MAE, Gaussian low-pass residual MAE, complementary high-pass residual MAE (all dex), radial change MAE over 25 annuli, and the central density contrast MAE (last two in percentage points). Central reduction is `100(1−C(P_s)/C(X))` with `C` the mean at `r<2`. CC-MAE compares this reduction's two adjacent signed cross-section differences with truth in each projection. It is computed jointly. The evaluation implementation uses float32 Gaussian filtering at sigma 2, radius 8, reflect, and float64 accumulation for frequency scores. Weight all three spatial channels, all three within-halo views, and halos equally at their respective levels. Confidence intervals use 1,000 paired halo draws with seed 2026. [Exact formulas and valid-value rules](FINAL_EXPERIMENT_SPEC.md#primary-scores-and-reduction)

Development table values for the four verified methods appear in the [results inventory](FINAL_RESULTS_INVENTORY.md#verified-development-metrics). Matched U-Net had the best unrounded Log MAE. PADT-Net reduced radial error from 7.566 to 6.186 pp, a paired difference of **−1.380 pp [−1.451, −1.308]**, while Log MAE and HF-MAE increased by **0.002834 dex** and **0.002046 dex**. CC-MAE point estimates were 8.877 and 8.773 pp. The paired CC difference interval included zero. PADT-Radial failed the earlier balanced selection's HF guardrail, and zero variants met all guardrails at 1%, 3% or 5%. Describe PADT-Net as the proposed radial-structure-aware method and report the fidelity trade-off. [Paired source CSV](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/paired_comparisons.csv) · [Selection result](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/selected_models.json)

### Supporting scientific comparisons

Use paired differences (candidate minus reference) under the same 834-halo benchmark. Keep the detailed TV and loss sweep records in the supplement.

| Question | Verified comparison | Main finding supported by original tables |
|---|---|---|
| Learned radial response | `radial-expert` vs `p4` | Radial Change MAE −0.642 pp [−0.679, −0.606], with Log MAE +0.00066 dex |
| Adaptive detail | `padt-adaptive` vs `padt-fixed` | HF-MAE −0.0031 dex [−0.0032, −0.0031] and Log MAE −0.0022 dex, with radial error +0.306 pp |
| Radial supervision | `padt-radial` vs `padt-adaptive` | Radial MAE −1.441 pp [−1.501, −1.380] with Log MAE +0.001345 dex |
| TV weights | `padt-radial`, TV weights .01, .025, .05, .1 and .5 | The .025 variant had 6.116 pp radial MAE and 0.0371 dex HF-MAE vs 6.186 pp and 0.0342 dex for `padt-radial`. At .5, radial MAE and HF-MAE degraded by +0.402 pp and +0.00917 dex versus `padt-radial` |
| Reconstruction–physics weighting | Zero-Log `padt-balance-00` vs `padt-tv-low` | Log MAE +0.0274 dex and radial MAE +0.033 pp [0.004, 0.060]. See the full coefficient table for intermediate weights and sum normalization |
| Extra HF or mass | `padt-tv-low-hf` and `padt-tv-low-mass` vs `padt-tv-low` | HF addition reduced HF-MAE by 0.000712 dex. The paired radial interval [−0.005, +0.002] pp included zero. Mass addition reduced radial MAE by 0.040 pp and increased Log MAE by 0.000759 dex |
| Combined objectives | `padt-multi-balanced` and `padt-multi-physical` vs `padt-multi-reconstruction` | Radial MAE differences −0.038 and −0.047 pp, with Log MAE increases +0.00424 and +0.01356 dex |

[Architecture ablation CSV](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/architecture_ablation.csv) · [Loss ablation CSV](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/loss_ablation.csv) · [Paired source CSV](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/paired_comparisons.csv) · [Exact nominal and normalized coefficients](../unified_darkmatter_all_redshifts/results/stage6_final_cv_v1/kuma/report/loss_coefficients.csv)

### Main paper figures

1. **Five-method benchmark.** Exactly the fixed registry and five errors, with separate scopes for development OOF and later held-out ensemble. The main table requires the pending Simple Function scoring and the held-out table requires completed locked scoring.
2. **Architecture.** Use the single schematic above with an annular mean equation and a two-line training legend (fit-only prior and learned deviation).
3. **Representative spatial reconstruction.** Use the median-rank CDM-only mass proxy aggregated across the three views of a halo, as in `evaluate.representative`, then projection zero. Show CDM/Identity, truth and the four fitted methods on identical density scales. Use signed CDM-relative response and signed log-residual panels with shared symmetric scales. Use native pixels, without artificial image smoothing. The four-panel existing historical report has its own model-panel selection policy. The new panel shows the final registry.
4. **Radial and central comparisons.** Use the three cross-section radial changes relative to CDM with frozen binning, and alignment to true SIDM. Show the central response at each cross-section with the two signed adjacent contrasts. Use halo-based confidence intervals. A chart of population mean signed contrasts is descriptive. Report CC-MAE alongside for individual matched contrast error. Absolute and relative radial profiles plus additional native spatial examples go in the supplement. [Existing plot primitives](../unified_darkmatter_all_redshifts/dmbench/final_benchmark/report.py) · [Absolute/relative profile source](../unified_darkmatter_all_redshifts/results/stage6_final_cv_v1/kuma/report/profiles.csv)

### Claims pending or outside the evidence

Simple Function’s unified scores, the five-method comparison, reuse parity of new RF estimators and all held-out metrics, figures and intervals are pending. Cross-platform bitwise equivalence is unverified, and the preprocessed cache has no physical pixel area calibration. The LF/HF scores refer to a fixed Gaussian scale on projected density errors. A claim about 3D substructure recovery would require different evidence. A common offset in all three central reductions can cancel in CC-MAE. Intervals are conditional on the fitted models and snapshot halo grouping. Seed-to-seed variability and cross-redshift dependence remain unquantified.
