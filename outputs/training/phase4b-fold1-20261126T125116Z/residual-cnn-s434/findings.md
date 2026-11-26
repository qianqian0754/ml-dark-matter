# Phase 4B Residual CNN · Fold 1 validation

All methods scored the same 135 pairs in 45 halo groups. Training used 543 pairs in 181 groups. The 171 pairs in the held-out partition were reserved.

The accuracy Gaussian is log10 space at σ = 3 pixels. The structure Gaussian is raw space at σ = 1 pixel. The extended search used only the four prespecified additions to the original grid.

| Method | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Signed bias | Radial profile MAE | Central log MAE (dex) | Central signed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0.09425 | 0.143178 | 2.47497e+13 | 6.38066e+13 | 3.68387e+10 | 2.26206e+13 | 0.0776781 | 1.45086e+14 |
| Accuracy Gaussian | 0.0835677 | 0.12289 | 2.07762e+13 | 5.71487e+13 | -5.46249e+12 | 4.75722e+13 | 0.2548 | -6.77445e+14 |
| Structure Gaussian | 0.092005 | 0.136948 | 2.29389e+13 | 5.43993e+13 | 3.68387e+10 | 2.09359e+13 | 0.0667936 | -4.43365e+13 |
| Affine | 0.0942106 | 0.141348 | 2.46875e+13 | 6.14637e+13 | -5.87058e+12 | 3.26302e+13 | 0.0818313 | -1.46457e+14 |
| Residual CNN | 0.0750759 | 0.11399 | 1.88782e+13 | 4.98056e+13 | -5.33531e+12 | 2.30065e+13 | 0.0743113 | -5.88036e+12 |

Scores are averaged over projections within halo then across halos. RMSE averages per-image roots. Pooled pixel RMSE is available in the comparison JSON. Signed errors use prediction minus target. Central scores use radius < 2 pixels.

## Paired validation results

| Reference | Model relative log MAE reduction | Halos improved | Median gain (dex) | Gain IQR (dex) |
| --- | ---: | ---: | ---: | --- |
| Identity | 20.34% | 45/45 | 0.01938 | 0.01796 to 0.02038 |
| Accuracy Gaussian | 10.16% | 45/45 | 0.00869 | 0.00762 to 0.01008 |
| Structure Gaussian | 18.40% | 45/45 | 0.01717 | 0.01575 to 0.01864 |
| Affine | 20.31% | 45/45 | 0.01896 | 0.01801 to 0.02107 |

| Training-defined mass quartile | Validation halos | Identity | Accuracy Gaussian | Structure Gaussian | Affine | Residual CNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 0.096791 | 0.085664 | 0.095390 | 0.096696 | 0.076642 |
| 2 | 10 | 0.093597 | 0.082573 | 0.091513 | 0.093188 | 0.073869 |
| 3 | 12 | 0.093640 | 0.083253 | 0.091227 | 0.092952 | 0.074706 |
| 4 | 11 | 0.092738 | 0.082528 | 0.089609 | 0.093802 | 0.074869 |

## Training and checks

- 28,353 parameters and an 11 × 11 pixel theoretical receptive field. Adam used seed 434, batch size 16, and learning rate 0.001.
- The eight-example check decreased standardized L1 from 0.240478 to 0.197636. The two smoke epochs completed with finite gradients. Scaled standardized L1 and shared log MAE agreed within 3.80e-09 dex on eight training pairs.
- Selected epoch 73 after 88 epochs. The reloaded checkpoint reproduced 0.07507593 dex on the full validation set.
- Device mps with PyTorch 2.15.0. Training and validation took 104.7 s. Process peak RSS was 1.53 GiB. The configuration records versions and backend reproducibility limits.
- MPS driver allocation after checkpoint evaluation was 1.07 GiB.

## Interpretation and limitations

The Residual CNN's whole-map log MAE was 0.075076 dex, and its central log MAE was 0.074311 dex. The accuracy Gaussian central error was 0.254800 dex and the structure Gaussian central error was 0.066794 dex. Its own central signed error was -5.880e+12 in stored values. See the annular curves and the high-central-error example for the spatial pattern of these differences.

The examples include the largest and smallest gains against the accuracy Gaussian, a high-central-error case, and a near-median case, using distinct halos. Pooled color limits apply only to the figures. The provisional radial geometry uses the array midpoint and pixel units. Simulation normalization, physical scaling, and map alignment remain unresolved. These results describe only this z = 0 validation fold and checkpoint selection.

[Learning curves](learning_curves.png) · [Radial profiles](radial_profiles.png) · [Validation examples](validation_examples.png) · [Gaussian references](gaussian_references.json)

Reproduce from the repository root with `.venv/bin/python -B -m src.train --device mps --model residual-cnn --seed 434`. The run creates a new timestamped directory.
