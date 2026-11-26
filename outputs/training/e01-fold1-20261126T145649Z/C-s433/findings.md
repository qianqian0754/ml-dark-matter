# Phase E01 Residual U-Net · Fold 1 validation

All methods scored the same 135 pairs in 45 halo groups. Training used 543 pairs in 181 groups. The 171 pairs in the held-out partition were reserved.

The accuracy Gaussian is log10 space at σ = 3 pixels. The structure Gaussian is raw space at σ = 1 pixel. The extended search used only the four prespecified additions to the original grid.

| Method | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Signed bias | Radial profile MAE | Central log MAE (dex) | Central signed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0.09425 | 0.143178 | 2.47497e+13 | 6.38066e+13 | 3.68387e+10 | 2.26206e+13 | 0.0776781 | 1.45086e+14 |
| Accuracy Gaussian | 0.0835677 | 0.12289 | 2.07762e+13 | 5.71487e+13 | -5.46249e+12 | 4.75722e+13 | 0.2548 | -6.77445e+14 |
| Structure Gaussian | 0.092005 | 0.136948 | 2.29389e+13 | 5.43993e+13 | 3.68387e+10 | 2.09359e+13 | 0.0667936 | -4.43365e+13 |
| Affine | 0.0942106 | 0.141348 | 2.46875e+13 | 6.14637e+13 | -5.87058e+12 | 3.26302e+13 | 0.0818313 | -1.46457e+14 |
| Residual U-Net | 0.0747483 | 0.114387 | 1.87062e+13 | 4.95064e+13 | -6.41089e+12 | 2.39502e+13 | 0.0789513 | -1.65711e+14 |

Scores are averaged over projections within halo then across halos. RMSE averages per-image roots. Pooled pixel RMSE is available in the comparison JSON. Signed errors use prediction minus target. Central scores use radius < 2 pixels.

## Paired validation results

| Reference | Model relative log MAE reduction | Halos improved | Median gain (dex) | Gain IQR (dex) |
| --- | ---: | ---: | ---: | --- |
| Identity | 20.69% | 45/45 | 0.01961 | 0.01816 to 0.02051 |
| Accuracy Gaussian | 10.55% | 45/45 | 0.00889 | 0.00777 to 0.01009 |
| Structure Gaussian | 18.76% | 45/45 | 0.01742 | 0.01567 to 0.01878 |
| Affine | 20.66% | 45/45 | 0.01946 | 0.01746 to 0.02175 |

| Training-defined mass quartile | Validation halos | Identity | Accuracy Gaussian | Structure Gaussian | Affine | Residual U-Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 0.096791 | 0.085664 | 0.095390 | 0.096696 | 0.075835 |
| 2 | 10 | 0.093597 | 0.082573 | 0.091513 | 0.093188 | 0.073643 |
| 3 | 12 | 0.093640 | 0.083253 | 0.091227 | 0.092952 | 0.074464 |
| 4 | 11 | 0.092738 | 0.082528 | 0.089609 | 0.093802 | 0.074877 |

## Training and checks

- 129,553 parameters and an 56 × 56 pixel theoretical receptive field. Adam used seed 433, batch size 16, and learning rate 0.001.
- The eight-example check decreased standardized L1 from 0.250862 to 0.195875. The two smoke epochs completed with finite gradients. Scaled standardized L1 and shared log MAE agreed within 3.44e-09 dex on eight training pairs.
- Selected epoch 43 after 58 epochs. The reloaded checkpoint reproduced 0.07474826 dex on the full validation set.
- Device mps with PyTorch 2.15.0. Training and validation took 179.6 s. Process peak RSS was 1.57 GiB. The configuration records versions and backend reproducibility limits.
- MPS driver allocation after checkpoint evaluation was 1.25 GiB.

## Interpretation and limitations

The Residual U-Net's whole-map log MAE was 0.074748 dex, and its central log MAE was 0.078951 dex. The accuracy Gaussian central error was 0.254800 dex and the structure Gaussian central error was 0.066794 dex. Its own central signed error was -1.657e+14 in stored values. See the annular curves and the high-central-error example for the spatial pattern of these differences.

The examples include the largest and smallest gains against the accuracy Gaussian, a high-central-error case, and a near-median case, using distinct halos. Pooled color limits apply only to the figures. The provisional radial geometry uses the array midpoint and pixel units. Simulation normalization, physical scaling, and map alignment remain unresolved. These results describe only this z = 0 validation fold and checkpoint selection.

[Learning curves](learning_curves.png) · [Radial profiles](radial_profiles.png) · [Validation examples](validation_examples.png) · [Gaussian references](gaussian_references.json)

Reproduce from the repository root with `.venv/bin/python -B -m src.train --device mps --model residual-unet --seed 433`. The run creates a new timestamped directory.
