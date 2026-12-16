# Paper technical reference

## Data and prediction task

A finite, positive CDM+baryons projected density image of size 1 × 100 × 100 predicts three positive SIDM+baryons maps at 0.1, 0.3 and 1.0 cm²/g, in that order. Input consists of one view. Radius and other features are derived from that image and its grid. Filter for four valid positive finite channels and complete projection triplets. Group by snapshot, keyed by redshift and match ID. The 3,126 projections from 1,042 snapshot halos span z = 0, 0.125, 0.25 and 0.375. Seed 433 gives the mass-balanced split of 834 development halos (2,502 projections) and 208 internally held-out halos (624 projections). The five development assessment folds contain 498, 501, 501, 501 and 501 projections, respectively. Sort by CDM mass and halo key, sample one test halo per mass block, then permute five development labels within subsequent mass blocks using the same seeded generator. The frozen manifest supplies membership for every row. The new raw reader verifies native development maps without accessing the locked density values. Development halo/projection counts are 219/657 at z = 0, 203/609 at 0.125, 204/612 at 0.25 and 208/624 at 0.375. Cross-snapshot lineage is unknown. [Data receipt and split details](DATA.md)

## The four baselines

- **Identity.** Repeat the CDM density in all three channels.
- **Simple Function.** For each cross-section fit a signed additive correction `c ln[a(r+b)]/(r+b)` to the equal-halo mean of the true-minus-CDM native annular densities on four non-outer folds. Fit `b` on [0.05, 500] px by a 65-point grid and bounded refinement in log offset. At each offset solve for the two linear coefficients `c` and `h = c ln(a)` with equal annulus weights. Evaluate the curve at native pixel radii including the corners, add it to CDM, then apply the positive floor `10^-6 X`. The five saved coefficient sets and native predictions supply the OOF benchmark.
- **Random Forest.** One multi-output estimator for `q_s = (log10(Y_s) − log10(X))/σ`. Fit-only `μ, σ` standardize log CDM. The eight pixel features are standardized log CDM, radius/50, Gaussian means at 1, 3 and 7 px, local standard deviation at 3 px, gradient magnitude and image mean. Use paired quarter turns, 256 pixels per view without replacement with sampling seed 433+991, and 200 trees with max depth 20, minimum leaf size 20, squared error, all features, bootstrap and estimator seed 433. Fit four non-outer folds. Decode `X·10^(σq_s)` and apply the same floor.
- **U-Net.** `matched-unet` uses standardized log CDM and radius/50, widths 16/32/64, two 3×3 reflection-padded convolutions with ReLU per block, max pooling, bilinear skip-sized upsampling with concatenated skip features, and a zero-initialized 1×1 three-channel head. Use the same log-ratio decode and floor with its own fitted statistics. The **118,163** parameters are trained with direct decoded Log MAE.

## PADT-Net forward pass

The final identity is `padt-radial`. Let `A_k` be the mean in annulus k (25 bins of width 2 px in the r<50 disk), `X` the native CDM image, and `G` the separable half-sample reflect Gaussian (σ=2 px, radius 8 px). The halo-balanced fit prior is `ρ̄_sk = mean_fit[A_k(Y_s)/A_k(X)]`. The four annular feature groups are log means, coefficients of variation, log-mean differences and enclosed fractions. Four whole-map log statistics (mean, population standard deviation, minimum and maximum) complete 104 features. Enclosed fractions are cumulative annular mass within the disk. The fit-only radial feature scale has a floor of 10⁻⁵. Standardize on the fit fold(s). Apply the 104→128→64→75 SiLU MLP with zero final weights and bias, then decode `ρ_sk = ρ̄_sk exp(MLP_sk)`.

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

For outer fold k the neural monitor is (k−1) mod 5, leaving three fit folds for neural statistics and updates. Simple Function and RF use all four non-outer folds. The outer targets only contribute to evaluation. Spatial fits use the four paired right-angle rotations, seed 433, batch size 16, fixed epoch 30, AdamW with weight decay 0.0001, gradient clipping at 2 and cosine decay from 0.001 to 0.00001. The radial expert is pretrained for the same horizon on unrotated fit images against annular ratio MSE. Select the lowest monitor radial MSE, with earlier epoch on a tie. Transfer its MLP weights if monitor Radial Change MAE improves over the prior by at least 2%. An accepted radial group uses 0.0001 to 0.000001. Joint training updates all three groups. CUDA BF16 trains the network with float32 physical operations. Inference uses float32 neural forward passes. Final spatial archives use epoch 30.

The ordered weights are `[1, 0.1, 0, 0, 0]` for Log MAE, radial MSE, TV response, HF and mass. For raw loss `L_j` use scale `r_log/r_j` with `r_j = max(mean_fit L_j(P4), 10^-6)` from the fit-only empirical-prior forecast. The log reconstruction term averages the absolute log10 residual. The active radial loss is mean squared `A_k(P−Y)/A_k(X)`. TV is the sum of absolute horizontal and vertical first differences divided by map mass. The raw TV term is the absolute prediction-versus-truth normalized-TV difference relative to CDM TV, with zero CDM TV excluded, in percentage points. The raw HF term averages the absolute complementary Gaussian component of the log residual. The raw mass term averages `abs(sum(P)/sum(Y)−1)`. The frozen supplementary global multiplier also applies when specified. Each fold’s total loss coefficient is the nominal term weight times that multiplier times `r_log/r_j`. The configuration uses the term “effective” for the first two factors before division by the reference. [Exact configurations](../configs/neural.json) · [Per-fold coefficients](../paper_results/loss_coefficients.csv)

## Scoring

Log MAE, LF-MAE and HF-MAE use the log10 density residual with a float32 sigma-2, radius-8 Gaussian using reflect boundaries for LF and its complementary residual for HF. Frequency score means accumulate in float64. If `e = log10(P)−log10(Y)`, these are mean absolute values of `e`, `G(e)` and `e−G(e)`, respectively. The Gaussian residual components share spatial frequencies. Radial Change MAE is the mean over rings of `100 |A_k(P)-A_k(Y)|/A_k(X)`. CC-MAE averages the absolute errors in the two adjacent differences of `100(1−C(P_s)/C(X))`, where C is the mean inside r<2 px. The first three errors use dex, the last two percentage points. CC-MAE is joint across cross-sections. Four spatial metrics are also reported per cross-section.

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

## Verified development benchmark

| Method | Log MAE (dex) | LF-MAE (dex) | HF-MAE (dex) | Radial Change MAE (pp) | Central Density Contrast MAE (pp) |
|---|---|---|---|---|---|
| Identity | 0.0953 | 0.0682 | 0.0474 | 6.911 | 11.702 |
| Simple Function | 0.1184 | 0.0963 | 0.0455 | 11.116 | 9.036 |
| Random Forest | 0.0770 | 0.0595 | 0.0344 | 6.332 | 8.653 |
| U-Net | 0.0740 | 0.0586 | 0.0322 | 7.566 | 8.877 |
| PADT-Net | 0.0768 | 0.0594 | 0.0342 | 6.186 | 8.773 |

## Learned and analytical predictions

All three learned methods have lower errors than Simple Function on all five scores. Simple Function has Log MAE 0.1184 dex and Radial Change MAE 11.116 pp. It improves on Identity in HF-MAE and CC-MAE, with higher Log, LF and radial errors. PADT reduces Log MAE by 35.1% and radial error by 44.3% relative to Simple Function.

## Spatial reconstruction and radial fidelity

U-Net has the lowest Log, LF and HF errors (0.0740, 0.0586 and 0.0322 dex). PADT has the lowest radial error at 6.186 pp. Its change versus U-Net is -1.380 [-1.451, -1.308] pp (18.2% lower), and versus RF it is -0.146 [-0.189, -0.104] pp. Its HF-MAE is 6.36% higher than U-Net. That exceeds the earlier 5% reconstruction ceiling. No PADT variant met all earlier balanced guardrails at 1%, 3% or 5%.

## Central physical response

Mean central reductions for PADT versus truth at 0.1, 0.3 and 1.0 cm²/g are 4.69 vs 4.61, 10.70 vs 10.60, 21.82 vs 21.70 pp. RF has the lowest individual-halo CC-MAE (8.653 pp), followed by PADT (8.773 pp). PADT minus RF CC-MAE is 0.120 [0.008, 0.226] pp. The paired PADT minus U-Net CC-MAE interval includes zero.

## PADT components and training objectives

The radial expert changes radial MAE by -0.642 [-0.679, -0.606] pp versus the prior. Adaptive detail changes HF-MAE by -0.0031 [-0.0032, -0.0031] dex versus fixed detail. At the same architecture, adding radial supervision changes radial MAE by -1.441 [-1.501, -1.380] pp. At the strongest TV weight, radial error is higher than without TV. Reducing reconstruction weight can preserve or improve radial error while making pixel reconstruction worse. The strongest TV weight increased radial error by 0.402 [0.369, 0.435] pp and HF error by 0.00917 [0.00909, 0.00925] dex versus PADT-radial. Adding HF at the low TV weight changed HF-MAE by −0.000712 [−0.000724, −0.000701] dex. Adding mass at that weight changed radial MAE by −0.040 [−0.064, −0.015] pp and raised Log MAE by 0.000759 dex. The physical-only multi-objective variant lowered radial MAE by 0.047 [0.022, 0.074] pp relative to the reconstruction-focused objective and raised Log MAE by 0.01356 dex. These comparisons describe changes in projected metrics under the tested training objectives. [Architecture results](../paper_results/architecture_ablation.csv) · [Loss results](../paper_results/loss_ablation.csv) · [Paired intervals](../paper_results/ablation_paired.csv)

## Limitations

- All scores are development out-of-fold estimates. Historical CDM/SIDM0.1 exploratory metrics covered all 624 projections in the current internal held-out partition. At z=0, 31 current held-out halos were in the earlier formal development/refit set and another 15 had been scored. The frozen all-redshift fits use development rows only.
- Simple Function and Random Forest fit four development folds. The neural models fit three plus a separate monitor and use fixed epoch-30 forecasts. PADT adds radial pretraining and transfer. Intervals condition on the existing fitted models and snapshot halo grouping. Cross-redshift lineage and seed sensitivity remain unquantified.
- A Gaussian high-pass residual measures reconstruction at a fixed projected pixel scale. Central contrast can cancel a common reduction bias. Population mean response agreement does not establish per-halo accuracy.


## Frozen configuration rationale

The comparison retained the reviewed 200-tree RF setting, the matched-width U-Net spatial control and the PADT architecture with a CDM-only radial expert, a fixed two-pixel separation scale and bounded adaptive detail. The ablations compare these components and objectives using the established shared split. The radial-only auxiliary weight of 0.1 preserves the tested PADT variant with the documented radial-versus-reconstruction trade-off. The earlier balanced selection found no eligible PADT candidate, and the final registry retains PADT-radial as the proposed method for the scientific comparison. A limited projected view, unobserved three-dimensional state and the frozen architectures are plausible contributors to remaining errors. The experiments provide empirical evidence for this task and leave a theoretical information bound undetermined. [Reviewed model specification](../../darkmatter_finalization/FINAL_MODEL_SPEC.md) · [Frozen experiment specification](../../darkmatter_finalization/FINAL_EXPERIMENT_SPEC.md)

## Result sources

- Four reference benchmark rows and the original selection outcome are in the unchanged [formal archive](../../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/). Simple Function uses the five original signed additive coefficient sets and row-aligned out-of-fold arrays. [Artifact ledger](PRETRAINED_ARTIFACTS.json)
- Full precision, 834-halo benchmark and paired intervals are available in the [lightweight numeric table](../paper_results/benchmark.csv) and [paired table](../paper_results/benchmark_paired.csv). The [full generated benchmark folder](../results/submission/benchmark/) contains projection, halo, fold, redshift and cross-section scores and the annular and central tables.
- PADT investigation data and coefficients are in [architecture_ablation.csv](../paper_results/architecture_ablation.csv), [loss_ablation.csv](../paper_results/loss_ablation.csv), [loss_coefficients.csv](../paper_results/loss_coefficients.csv) and [ablation_paired.csv](../paper_results/ablation_paired.csv). [Paper figure inventory](../paper_results/FIGURE_INVENTORY.md) · [Local HTML publication](../results/submission/report/index.html) · [Lightweight publication provenance](../paper_results/provenance.json)

## Data, software and disclosure

Simulations are from the BAHAMAS family. Cite McCarthy et al., *The BAHAMAS project: calibrated hydrodynamical simulations for large-scale structure cosmology* (2017), and Robertson et al., *Observable tests of self-interacting dark matter in galaxy clusters: cosmological simulations with SIDM and baryons* (2019). The project provider supplied the matched projected dataset under course/lab access. [BAHAMAS](https://doi.org/10.1093/mnras/stw2792) · [BAHAMAS-SIDM](https://academic.oup.com/mnras/article/488/3/3646/5530780) · [Data access details](DATA.md)

The code uses NumPy for array operations, SciPy for Gaussian filtering and scalar optimization, scikit-learn for RF, Joblib for estimator serialization, PyTorch for model training and inference, and Matplotlib for figures. The original lightweight U-Net follows the encoder–decoder design with skip connections. [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [scikit-learn](https://scikit-learn.org/) · [Joblib](https://joblib.readthedocs.io/en/stable/) · [PyTorch](https://pytorch.org/) · [Matplotlib](https://matplotlib.org/) · [U-Net](https://arxiv.org/abs/1505.04597) · [Reproduction runtime](REPRODUCIBILITY.md)

The dataset contains simulated densities and simulation identifiers. Access terms for the matched maps and trained weights govern redistribution. Predictions are conditional on the simulations and projected map representation. Codex assisted with the standalone implementation, documentation and verification in this consolidation. That describes this work only. The team can record its own additional AI use and ethics work in the course submission. [EPFL CS-433](https://www.epfl.ch/labs/mlo/machine-learning-cs-433/) · [EPFL ML4Science](https://www.epfl.ch/labs/mlo/ml4science/)


## Separate analytical baseline investigation

The frozen five-model benchmark above retains the additive Simple Function. The separately evaluated mass-independent candidate uses one shared five-parameter shape in annular log-density-ratio space, with q fixed at zero. Fit rows are the four non-outer development folds. At inference it multiplies CDM by the fitted factor within each of the 25 rings and preserves CDM outside radius 50. The authors must approve any replacement explicitly before formal prediction freezing. [Six-model evidence](../paper_ready/analytical_investigation/RESULTS_ANALYSIS.md) · [Final execution](FINAL_EXECUTION.md)
