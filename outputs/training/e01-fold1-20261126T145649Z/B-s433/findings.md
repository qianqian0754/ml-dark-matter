# Phase E01 Direct U-Net · Fold 1 validation

All methods scored the same 135 pairs in 45 halo groups. Training used 543 pairs in 181 groups. The 171 pairs in the held-out partition were reserved.

The accuracy Gaussian is log10 space at σ = 3 pixels. The structure Gaussian is raw space at σ = 1 pixel. The extended search used only the four prespecified additions to the original grid.

| Method | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Signed bias | Radial profile MAE | Central log MAE (dex) | Central signed error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0.09425 | 0.143178 | 2.47497e+13 | 6.38066e+13 | 3.68387e+10 | 2.26206e+13 | 0.0776781 | 1.45086e+14 |
| Accuracy Gaussian | 0.0835677 | 0.12289 | 2.07762e+13 | 5.71487e+13 | -5.46249e+12 | 4.75722e+13 | 0.2548 | -6.77445e+14 |
| Structure Gaussian | 0.092005 | 0.136948 | 2.29389e+13 | 5.43993e+13 | 3.68387e+10 | 2.09359e+13 | 0.0667936 | -4.43365e+13 |
| Affine | 0.0942106 | 0.141348 | 2.46875e+13 | 6.14637e+13 | -5.87058e+12 | 3.26302e+13 | 0.0818313 | -1.46457e+14 |
| Direct U-Net | 0.0745119 | 0.113898 | 1.89277e+13 | 5.03631e+13 | -4.88754e+12 | 2.53404e+13 | 0.0964713 | -2.46238e+14 |

Scores are averaged over projections within halo then across halos. RMSE averages per-image roots. Pooled pixel RMSE is available in the comparison JSON. Signed errors use prediction minus target. Central scores use radius < 2 pixels.

## Paired validation results

| Reference | Model relative log MAE reduction | Halos improved | Median gain (dex) | Gain IQR (dex) |
| --- | ---: | ---: | ---: | --- |
| Identity | 20.94% | 45/45 | 0.01986 | 0.01873 to 0.02104 |
| Accuracy Gaussian | 10.84% | 45/45 | 0.00932 | 0.00816 to 0.01040 |
| Structure Gaussian | 19.01% | 45/45 | 0.01798 | 0.01577 to 0.01923 |
| Affine | 20.91% | 45/45 | 0.01960 | 0.01805 to 0.02225 |

| Training-defined mass quartile | Validation halos | Identity | Accuracy Gaussian | Structure Gaussian | Affine | Direct U-Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 0.096791 | 0.085664 | 0.095390 | 0.096696 | 0.075608 |
| 2 | 10 | 0.093597 | 0.082573 | 0.091513 | 0.093188 | 0.073008 |
| 3 | 12 | 0.093640 | 0.083253 | 0.091227 | 0.092952 | 0.074327 |
| 4 | 11 | 0.092738 | 0.082528 | 0.089609 | 0.093802 | 0.074884 |

## Training and checks

- 129,553 parameters and an 56 × 56 pixel theoretical receptive field. Adam used seed 433, batch size 16, and learning rate 0.001.
- The eight-example check decreased standardized L1 from 0.843372 to 0.211316. The two smoke epochs completed with finite gradients. Scaled standardized L1 and shared log MAE agreed within 1.17e-08 dex on eight training pairs.
- Selected epoch 58 after 73 epochs. The reloaded checkpoint reproduced 0.07451191 dex on the full validation set.
- Device mps with PyTorch 2.15.0. Training and validation took 226.8 s. Process peak RSS was 1.57 GiB. The configuration records versions and backend reproducibility limits.
- MPS driver allocation after checkpoint evaluation was 1.25 GiB.

## Interpretation and limitations

The Direct U-Net's whole-map log MAE was 0.074512 dex, and its central log MAE was 0.096471 dex. The accuracy Gaussian central error was 0.254800 dex and the structure Gaussian central error was 0.066794 dex. Its own central signed error was -2.462e+14 in stored values. See the annular curves and the high-central-error example for the spatial pattern of these differences.

The examples include the largest and smallest gains against the accuracy Gaussian, a high-central-error case, and a near-median case, using distinct halos. Pooled color limits apply only to the figures. The provisional radial geometry uses the array midpoint and pixel units. Simulation normalization, physical scaling, and map alignment remain unresolved. These results describe only this z = 0 validation fold and checkpoint selection.

[Learning curves](learning_curves.png) · [Radial profiles](radial_profiles.png) · [Validation examples](validation_examples.png) · [Gaussian references](gaussian_references.json)

Reproduce from the repository root with `.venv/bin/python -B -m src.train --device mps --model direct-unet --seed 433`. The run creates a new timestamped directory.
