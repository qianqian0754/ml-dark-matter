# Final model specification

Model identities and parameter counts below were verified from the existing code and formal fold artifacts. Functions are identified by their current source paths relative to `unified_darkmatter_all_redshifts/`. The final config proposed for consolidation should pin references and hashes, leaving numerical settings in their current authoritative files.

## Identity

`identity` duplicates the input across the three channels. `dmbench/classical.py::classical_predict` implements this with `repeat` and `dmbench/stage6/final_cv/workflow.py::forecasts` writes the exact native CDM values with checkpoint ID `cdm-identity`. There is no fitting. The benchmark audited equality against the source CDM channel.

## Simple Function

The intended method is **`simple_function`**, explicitly registered in `dmbench/benchmark.py::fit_job`, documented in the source `README.txt`, and exercised by `tests/test_scientific.py::test_simple_function_fits_signed_delta_and_is_real_in_corners`. Its fitter and evaluator are `dmbench/classical.py::fit_simple` and `classical_predict`. The historical redshift-zero `src/radial_baselines.py` at Git commit `81cd787` used a quadratic in log radius, a signed radial Gaussian, and a log-radius spline to fit **log-ratio** corrections. The authoritative `simple_function` ID and native additive recipe in all five current job receipts identify the intended function uniquely. Log-affine, Gaussian image smoothing and `p4` have distinct source IDs and recipes.

For cross-section `s`, with `r` the pixel distance from `(49.5,49.5)`, the signed native-density correction is

```text
f_s(r) = c_s ln[a_s (r + b_s)] / (r + b_s)
       = [c_s ln(r + b_s) + h_s] / (r + b_s), h_s = c_s ln(a_s)
raw_s(r) = X(r) + f_s(r)
P_s(r) = max(raw_s(r), 10^-6 X(r))
```

`ln` is the natural logarithm. `b_s` is a pixel-radius offset in `[0.05,500]`. `a_s > 0` scales the log argument in pixel coordinates. `c_s` permits either sign and `h_s` is the fitted intercept numerator. Both numerator coefficients have native-density times pixel units under this parametrization. Fitting needs matched CDM/SIDM triplets from the four development training folds. For each `s`, it forms the 25 annular means of `Y_s−X`, averages the three projections within each halo, then averages halos equally. The fitted target is divided by the fit CDM mean for numerical scaling. For a candidate `b`, the design columns are the actual bin averages of `ln(r+b)/(r+b)` and `1/(r+b)`. Solve two linear coefficients by least squares with equal annulus weights, scan 65 points in `ln(b)`, then use bounded `minimize_scalar` between the best grid point’s neighboring endpoints (`xatol=1e-9`). Rescale `c` and `h` to native units. Reject degenerate `abs(c) ≤ 1e-30`. The JSON may store `a: null` when `exp(h/c)` is outside its representable guard interval. Prediction uses the equivalent `c,h` expression, applies the same function in the corners beyond `r=50`, and uses `dmbench/neural.py::project_positive`, which rejects nonfinite predictions and clips elementwise against the CDM-relative floor.

All five fits already exist. Each historical `complete.json` contains three ordered `(a, log_a, b, c, h)` records and fit diagnostics. Use the fifteen sets linked by fold in the results inventory. Forecast input is the CDM map and the fixed pixel grid. Unified scoring uses the immutable float64 predictions in the historical bundle. [Results inventory](FINAL_RESULTS_INVENTORY.md)

## Random Forest

Final name `rf` comes from the `random_forest` jobs in `benchmark_v1`, pinned through `dmbench/stage5_cv/archives.py::catalog/rf_forecast`. `dmbench/classical.py::pixel_features` uses eight image-only features, in order:

1. `z = (log10(X) − μ)/σ` at the pixel, with fit-only pooled log-CDM pixel mean and standard deviation.
2. `r/50` on the fixed grid.
3. Local Gaussian means of `z` at sigma 1, 3 and 7 px, with `reflect` padding, as three separate features.
4. Local standard deviation `sqrt(max(G_3(z²) − G_3(z)²,0))`.
5. Magnitude of `np.gradient(z)` in the two spatial directions.
6. Global mean of `z` repeated over the image.

The features are float32. `dmbench/transforms.py::Transform.target` sets `q_s = (log10(Y_s)−log10(X))/σ` as three float32 targets. Each fit map contributes all four paired quarter turns (including the original) with 256 uniformly sampled pixels without replacement per view from one shared `default_rng(433+991)` stream. A single multi-output `RandomForestRegressor` fits the same sampled coordinates for all three targets. The frozen settings are **200 trees, max depth 20, minimum leaf size 20, squared error, `max_features=1.0`, bootstrap true, `n_jobs=4`, forest seed 433**. No monitor checkpoint selection is involved. Inference predicts one three-component residual per native pixel, decodes with `X × 10^(σ q_s)`, and uses the same finite check and `10^-6 X` floor. Inference uses the unrotated input. Four fit folds supply 2,004 or 2,001 projections and 2,052,096 or 2,049,024 sampled pixels. [Historical settings](../unified_darkmatter_all_redshifts/configs/all_redshifts_rot4_logratio.json) · [RF implementation](../unified_darkmatter_all_redshifts/dmbench/classical.py) · [Target transform](../unified_darkmatter_all_redshifts/dmbench/transforms.py)

## U-Net (`matched-unet`)

`dmbench/stage6/padt_v2/train.py::MatchedUNet` uses `dmbench/models.py::UNet(2,(16,32,64))`. Its two feature planes are `(log10(X)−μ)/σ` using fit-only log-CDM population statistics and `r/50`. Two 3×3 reflection-padded convolutions with ReLU form each block. The encoder at widths 16 and 32 uses 2×2 max pooling twice, reaching a width-64 bottleneck. Decoder steps bilinearly upsample to each skip size with `align_corners=False`, concatenate the matching encoder features and use width-32 then width-16 blocks. A zero-initialized 1×1 head emits three correction maps `q_s`. Decode in float32 as `max(X × 10^(σ q_s), 10^-6 X)`. This makes the head a standardized log-density residual. Optimize direct Log MAE on decoded predictions with weight and scale both equal to one. **118,163 trainable parameters**, counted directly and loaded strictly from all five formal checkpoints. The training roles and schedule are in the shared table below. The benchmark’s historical `unet` is an epoch-80 different fit cohort and stays out of this registry.

## PADT-Net (`padt-radial`)

`dmbench/stage6/padt_v2/train.py::model_for` dispatches the exact `padt-radial` ID to `dmbench/stage6/padt/model.py::PADTNet`. Geometry and physics operations come from `dmbench/stage6/padt/physics.py` and `dmbench/architectures.py`.

### Radial expertise from one image

The disk is `r < 50` with 25 two-pixel bins. Let `A_k` denote an annular mean and `N_k` its pixel count. Derive four sets of 25 CDM features from `log10(A_k(X))`, coefficient of variation (`std/mean` with a nonnegative variance clamp and map-mean scaling), backward differences of the log annular means (first difference replicated into the first bin), and cumulative annular sum `cumsum(N_k A_k(X))` divided by final disk sum. Add the mean, population standard deviation, minimum and maximum of image-wide `log10(X)`. Standardize the resulting 104 features with fit-only feature means and standard deviations (std floor `10^-5`). Compute the prior `ρ̄_sk` from `A_k(Y_s)/A_k(X)`, averaging projections within a fit halo, then weighting halos equally. Fit-only CDM log scale `σ` uses `sqrt(max(Var(log10(X)),10^-12))`. These quantities are stored in the fold’s `statistics/fit.json`.

```text
q = MLP(standardized_104_features), reshape q to (3,25)
ρ_sk = ρ̄_sk × exp(q_sk)
```

The network is `104 → 128 → 64 → 75`, SiLU between linear layers, zero final weights and bias, so a fresh expert starts at its prior. It has **26,571** parameters. Standalone pretraining minimizes mean squared annular ratio error `mean((ρ_sk − A_k(Y_s)/A_k(X))²)` using only native fit images (no rot4 in this fit). Train 30 epochs. `best_radial` is the lowest monitor ratio MSE, earliest epoch on ties. Compare that checkpoint’s monitor Radial Change MAE with empirical P4 using identical monitor halos. Transfer the expert MLP weights only if the prior error is valid and positive and `(MAE_P4−MAE_expert)/MAE_P4 ≥ 0.02`. Otherwise initialize the fresh prior-anchored expert. Always keep the same fit-only buffers and joint objective. The decision source is `dmbench/stage6/padt_v2/selection.py::radial_decision/picks`. Final CV applies it in `workflow.py::make_refs/train_task` and verifies historical Fold 0 reuse.

### Spatial detail and physics-guided fusion

Let `ℓ = log10(X)`, `G` the frozen Torch separable Gaussian (sigma 2, radius 8, half-sample reflect via index selection, normalized float32 kernel). The original U-Net predicts a three-channel correction `u = U([(ℓ−μ)/σ, r/50])`. Its head is initialized to zero. The detail CNN takes `[(ℓ−μ)/σ, r/50, H/σ]`, where `H = ℓ−G(ℓ)`. Its two reflection-padded 3×3 convolutions are `3→16→3` with SiLU between them. The first layer uses the matched seed reset and the last weights and bias are zero, so the detail multiplier starts at one. The detail branch has **883** parameters.

```text
L = G(ℓ)
H = ℓ − L
m_s = 1 + 0.5 tanh(Detail_s([(ℓ−μ)/σ, r/50, H/σ]))
Z_s = L + G(σ u_s) + m_s H
B_s = 10^Z_s
P_s(i) = B_s(i) × [A_k(X) ρ_sk / A_k(B_s)]  when pixel i is in annulus k
P_s(i) = B_s(i)                             outside the disk
```

The shared annular factor enforces the desired mean `A_k(X)ρ_sk` and leaves relative pixel ratios within that ring invariant up to float arithmetic. Outside the disk the factor is one. This path yields positive density through exponentiation and positive annular factors, with archive validation rejecting nonfinite or nonpositive values. The matched U-Net's ratio floor is separate from the PADT fusion. Total trainable count is **145,617 = 118,163 + 26,571 + 883**. Statistics, the prior, coordinate grids, filter kernels, and annular operators carry no trainable parameters.

### Exact training controls

| Item | Frozen implementation |
|---|---|
| Joint PADT loss weights | `[1.0, 0.1, 0, 0, 0]` ordered Log MAE, annular radial MSE, TV response, high-pass MAE, relative map mass MAE. Final CV global multiplier for `padt-radial` is 1 |
| Active raw terms | `L_log = mean(abs(log10(P)−log10(Y)))` and `L_rad = mean((A_k(P−Y)/A_k(X))²)`. This radial training loss differs from the annular MAE used for evaluation |
| Fold normalization | Compute raw `L_j(P4)` against fit targets only in the original batched accumulation, with P4 made by applying the fit prior to tiled CDM. Let `r_j = max(mean_fit L_j(P4),10^-6)`. Optimize `Σ_j w_j (r_log/r_j)L_j`. The matched U-Net's sole log term is unscaled |
| Duration and seeds | 30 epochs for U-Net, radial expert and joint PADT, seed 433, batch size 16, training permutation generator seed `433+7001`. Use the same U-Net seed for both neural methods |
| Augmentation | Paired rot4 for U-Net and joint PADT, native views for standalone radial pretraining, unaugmented forecast |
| Optimizer | AdamW, weight decay `10^-4`, gradient norm clip 2, cosine schedule over the fixed 30 epochs. Standard `0.001 → 0.00001`, with `0.0001 → 0.000001` for the transferred expert group when accepted. Joint groups U-Net, radial MLP and detail CNN all remain trainable |
| Precision | Formal training uses CUDA BF16 autocast with explicitly float32 physical math. `forecast` evaluates in float32 without that training autocast |
| Primary checkpoints | `final`, epoch 30 for U-Net and PADT. Monitor best-pixel and physics checkpoints are ancillary. `best_radial` serves pretraining transfer and the standalone expert evidence |

[Model and initialization](../unified_darkmatter_all_redshifts/dmbench/stage6/padt/model.py) · [Forward, optimizer and fit](../unified_darkmatter_all_redshifts/dmbench/stage6/padt_v2/train.py) · [Objectives and annuli](../unified_darkmatter_all_redshifts/dmbench/stage6/padt/physics.py) · [Statistics](../unified_darkmatter_all_redshifts/dmbench/stage6/padt/protocol.py) · [Final CV normalization](../unified_darkmatter_all_redshifts/dmbench/stage6/final_cv/protocol.py) · [Base config](../unified_darkmatter_all_redshifts/configs/stage6_padt_v2_1.json) · [Final CV config](../unified_darkmatter_all_redshifts/configs/stage6_final_cv_v1.json)
