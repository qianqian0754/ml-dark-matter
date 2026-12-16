# Paper technical reference

## Data and prediction task

A finite, positive CDM+baryons projected density image of size 1 × 100 × 100 predicts three positive SIDM+baryons maps at 0.1, 0.3 and 1.0 cm²/g, in that order. Input consists of one view. Radius and other features are derived from that image and its grid. Filter for four valid positive finite channels and complete projection triplets. Group by snapshot, keyed by redshift and match ID. The 3,126 projections from 1,042 snapshot halos span z = 0, 0.125, 0.25 and 0.375. Seed 433 gives the mass-balanced split of 834 development halos (2,502 projections) and 208 internally held-out halos (624 projections). This report uses the five development folds. Cross-snapshot lineage is unknown.

## The four baselines

- **Identity.** Repeat the CDM density in all three channels.
- **Simple Function.** For each cross-section fit a signed additive correction `c ln[a(r+b)]/(r+b)` to the equal-halo mean of the true-minus-CDM native annular densities on four non-outer folds. Fit `b` on [0.05, 500] px by a 65-point grid and bounded refinement in log offset. At each offset solve for the two linear coefficients `c` and `h = c ln(a)` with equal annulus weights. Evaluate the curve at native pixel radii including the corners, add it to CDM, then apply the positive floor `10^-6 X`. The five saved coefficient sets and native predictions supply the OOF benchmark.
- **Random Forest.** One multi-output estimator for `q_s = (log10(Y_s) − log10(X))/σ`. Fit-only `μ, σ` standardize log CDM. The eight pixel features are standardized log CDM, radius/50, Gaussian means at 1, 3 and 7 px, local standard deviation at 3 px, gradient magnitude and image mean. Use paired quarter turns, 256 pixels per view without replacement with sampling seed 433+991, and 200 trees with max depth 20, minimum leaf size 20, squared error, all features, bootstrap and estimator seed 433. Fit four non-outer folds. Decode `X·10^(σq_s)` and apply the same floor.
- **U-Net.** `matched-unet` uses standardized log CDM and radius/50, widths 16/32/64, two 3×3 reflection-padded convolutions with ReLU per block, max pooling, bilinear skip-sized upsampling with concatenated skip features, and a zero-initialized 1×1 three-channel head. Use the same log-ratio decode and floor with its own fitted statistics. The **118,163** parameters are trained with direct decoded Log MAE.

## PADT-Net forward pass

The final identity is `padt-radial`. Let `A_k` be the mean in annulus k (25 bins of width 2 px in the r<50 disk), `X` the native CDM image, and `G` the separable half-sample reflect Gaussian (σ=2 px, radius 8 px). The halo-balanced fit prior is `ρ̄_sk = mean_fit[A_k(Y_s)/A_k(X)]`. The four annular feature groups are log means, coefficients of variation, log-mean differences and enclosed fractions. Four whole-map log statistics complete 104 features. Standardize on the fit fold(s). Apply the 104→128→64→75 SiLU MLP with zero final weights and bias, then decode `ρ_sk = ρ̄_sk exp(MLP_sk)`.

```text
ℓ = log10(X), low = G(ℓ), high = ℓ − low
u = U-Net([(ℓ−μ)/σ, r/50])
d = DetailCNN([(ℓ−μ)/σ, r/50, high/σ])
B_s = 10^[low + G(σu_s) + (1 + 0.5 tanh(d_s)) high]
P_s = B_s · A_k(X) ρ_sk / A_k(B_s)  inside annulus k
P_s = B_s                           outside the disk
```

The same spatial U-Net predicts three corrections. The reflection-padded 3→16→3 detail CNN uses SiLU and a zero final layer, initializing the multiplier to one. The annular factor enforces the predicted mean while preserving relative within-ring density ratios. Parameter count is **145,617**, from 118,163 spatial, 26,571 radial and 883 detail weights and biases.

## Training and checkpoint policies

Spatial fits use three non-outer folds and a distinct development monitor fold, rot4, seed 433, batch size 16, fixed epoch 30, AdamW with weight decay 0.0001, gradient clipping at 2 and cosine decay from 0.001 to 0.00001. The radial expert is pretrained for the same horizon on unrotated fit images against annular ratio MSE. Select the lowest monitor radial MSE, with earlier epoch on a tie. Transfer its MLP weights if monitor Radial Change MAE improves over the prior by at least 2%. An accepted radial group uses 0.0001 to 0.000001. Joint training updates all three groups. CUDA BF16 trains the network with float32 physical operations. Inference uses float32 neural forward passes. Final spatial archives use epoch 30.

The ordered weights are `[1, 0.1, 0, 0, 0]` for Log MAE, radial MSE, TV response, HF and mass. For raw loss `L_j` use scale `r_log/r_j` with `r_j = max(mean_fit L_j(P4), 10^-6)` from the fit-only empirical-prior forecast. The active radial loss is mean squared `A_k(P−Y)/A_k(X)`. This training loss and the absolute radial benchmark error answer different questions.

## Scoring

Log MAE, LF-MAE and HF-MAE use the log10 density residual with a float32 sigma-2, radius-8 Gaussian using reflect boundaries for LF and its complementary residual for HF. Frequency score means accumulate in float64. Radial Change MAE is the mean over rings of `100 |A_k(P)-A_k(Y)|/A_k(X)`. CC-MAE averages the absolute errors in the two adjacent differences of `100(1−C(P_s)/C(X))`, where C is the mean inside r<2 px. The first three errors use dex, the last two percentage points. CC-MAE is joint across cross-sections. Four spatial metrics are also reported per cross-section.

Average views equally within each snapshot halo and halos equally overall. The paired percentile intervals use 1,000 shared draws at seed 2026, with the 2.5th and 97.5th percentiles. Exact cohort coverage and positive finite values are checked for every method.

## Primary source map

The authoritative symbols are in the sibling research checkout. Integrity pins and fit IDs live in the published provenance and in `configs/benchmark.json`.

| Statement | Source |
|---|---|
| Cohort, split and channel order | `dmbench/data.py`, `dmbench/io.py`, frozen `cohort.npz` |
| Fitted analytical and forest methods | `dmbench/classical.py`, `dmbench/transforms.py`, `dmbench/neural.py::project_positive`, verified source job receipts |
| Spatial architecture and fit | `dmbench/models.py::UNet`, `dmbench/stage6/padt_v2/train.py`, `configs/stage6_padt_v2_1.json` |
| PADT physics, transfers and preprocessing | `dmbench/stage6/padt/{model,physics,protocol}.py`, `dmbench/stage6/padt_v2/selection.py`, fold statistics and checkpoint catalogs |
| Score definitions and bootstrap | `dmbench/final_benchmark/{metrics,evaluate}.py`, `configs/dm_final_benchmark_v1.json` |
