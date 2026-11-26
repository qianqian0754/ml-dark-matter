# Phase 4A residual CNN · Fold 1 validation

All methods scored the same 135 pairs in 45 halo groups. Training used 543 pairs in 181 groups. The 171 pairs in the held-out partition were reserved.

The accuracy Gaussian is log10 space at σ = 3 pixels. The structure Gaussian is raw space at σ = 1 pixel. The extended search used only the four prespecified additions to the original grid.

| Method | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Signed bias | Radial profile MAE | Central log MAE (dex) | Central signed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0.09425 | 0.143178 | 2.47497e+13 | 6.38066e+13 | 3.68387e+10 | 2.26206e+13 | 0.0776781 | 1.45086e+14 |
| Accuracy Gaussian | 0.0835677 | 0.12289 | 2.07762e+13 | 5.71487e+13 | -5.46249e+12 | 4.75722e+13 | 0.2548 | -6.77445e+14 |
| Structure Gaussian | 0.092005 | 0.136948 | 2.29389e+13 | 5.43993e+13 | 3.68387e+10 | 2.09359e+13 | 0.0667936 | -4.43365e+13 |
| Affine | 0.0942106 | 0.141348 | 2.46875e+13 | 6.14637e+13 | -5.87058e+12 | 3.26302e+13 | 0.0818313 | -1.46457e+14 |
| Residual CNN | 0.075378 | 0.114316 | 1.89083e+13 | 5.00184e+13 | -5.78965e+12 | 2.48888e+13 | 0.0940918 | -1.96909e+14 |

Scores are averaged over projections within halo then across halos. RMSE averages per-image roots. Pooled pixel RMSE is available in the comparison JSON. Signed errors use prediction minus target. Central scores use radius < 2 pixels.

## Paired validation results

| Reference | CNN relative log MAE reduction | Halos improved | Median gain (dex) | Gain IQR (dex) |
| --- | ---: | ---: | ---: | --- |
| Identity | 20.02% | 45/45 | 0.01899 | 0.01764 to 0.02034 |
| Accuracy Gaussian | 9.80% | 45/45 | 0.00856 | 0.00687 to 0.00973 |
| Structure Gaussian | 18.07% | 45/45 | 0.01674 | 0.01513 to 0.01848 |
| Affine | 19.99% | 45/45 | 0.01879 | 0.01745 to 0.02044 |

| Training-defined mass quartile | Validation halos | Identity | Accuracy Gaussian | Structure Gaussian | Affine | Residual CNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 0.096791 | 0.085664 | 0.095390 | 0.096696 | 0.077061 |
| 2 | 10 | 0.093597 | 0.082573 | 0.091513 | 0.093188 | 0.073930 |
| 3 | 12 | 0.093640 | 0.083253 | 0.091227 | 0.092952 | 0.075062 |
| 4 | 11 | 0.092738 | 0.082528 | 0.089609 | 0.093802 | 0.075203 |

## Training and checks

- 28,353 parameters and an 11 × 11 pixel theoretical receptive field. Adam used seed 433, batch size 16, and learning rate 0.001.
- The eight-example check decreased standardized L1 from 0.234634 to 0.201204. The two smoke epochs completed with finite gradients. Scaled standardized L1 and shared log MAE agreed within 2.67e-09 dex on eight training pairs.
- Selected epoch 58 after 73 epochs. The reloaded checkpoint reproduced 0.07537797 dex on the full validation set.
- Device mps with PyTorch 2.15.0. Training and validation took 87.8 s. Process peak RSS was 1.05 GiB. The configuration records versions and backend reproducibility limits.
- MPS driver allocation after checkpoint evaluation was 1.07 GiB.

## Interpretation and limitations

The CNN's whole-map log MAE was 0.075378 dex, and its central log MAE was 0.094092 dex. The accuracy Gaussian central error was 0.254800 dex and the structure Gaussian central error was 0.066794 dex. Its own central signed error was -1.969e+14 in stored values. See the annular curves and the high-central-error example for the spatial pattern of these differences.

The examples include the largest and smallest gains against the accuracy Gaussian, a high-central-error case, and a near-median case, using distinct halos. Pooled color limits apply only to the figures. The provisional radial geometry uses the array midpoint and pixel units. Simulation normalization, physical scaling, and map alignment remain unresolved. These results describe only this z = 0 validation fold and checkpoint selection.

[Learning curves](learning_curves.png) · [Radial profiles](radial_profiles.png) · [Validation examples](validation_examples.png) · [Gaussian grid](gaussian_candidates.json)

Reproduce from the repository root with `.venv/bin/python -B -m src.train --device mps`. The run creates a new timestamped directory.
