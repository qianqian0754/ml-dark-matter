# Phase 4B · Controlled Fold 1 model comparison

The matrix used the frozen z = 0 split and train-fitted transform. All configurations scored exactly 135 images from 45 validation halos. Training used 543 images from 181 halos. The 171 test pairs remained reserved.

## Whole-map and structural results

Mean ± sample SD for the same three seeds and halos. The SD describes training-run variability.

| Method | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Central log MAE (dex) | Central signed error | Radial profile MAE | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0.09425 | 0.143178 | 2.47497e+13 | 6.38066e+13 | 0.0776781 | 1.45086e+14 | 2.26206e+13 | 3.68387e+10 |
| Affine | 0.0942106 | 0.141348 | 2.46875e+13 | 6.14637e+13 | 0.0818313 | -1.46457e+14 | 3.26302e+13 | -5.87058e+12 |
| Accuracy Gaussian | 0.0835677 | 0.12289 | 2.07762e+13 | 5.71487e+13 | 0.2548 | -6.77445e+14 | 4.75722e+13 | -5.46249e+12 |
| Structure Gaussian | 0.092005 | 0.136948 | 2.29389e+13 | 5.43993e+13 | 0.0667936 | -4.43365e+13 | 2.09359e+13 | 3.68387e+10 |
| Residual CNN | 0.075155 ± 0.000196 | 0.114172 ± 0.000166 | 1.88832e+13 ± 2.3e+10 | 4.98568e+13 ± 1.43e+11 | 0.0810146 ± 0.0113 | -8.64724e+13 ± 9.89e+13 | 2.38149e+13 ± 9.69e+11 | -5.67331e+12 ± 2.97e+11 |
| Direct U-Net | 0.0743295 ± 0.00014 | 0.113477 ± 0.000107 | 1.87465e+13 ± 3.25e+10 | 4.99483e+13 ± 2.82e+11 | 0.087946 ± 0.0114 | -1.90759e+14 ± 7.5e+13 | 2.44082e+13 ± 2.08e+12 | -5.62111e+12 ± 7.39e+11 |
| Residual U-Net | 0.0746856 ± 6.73e-06 | 0.11422 ± 0.000111 | 1.87894e+13 ± 7.29e+10 | 4.96288e+13 ± 2.34e+11 | 0.0739174 ± 0.00306 | -1.06617e+14 ± 3.3e+13 | 2.25362e+13 ± 4.52e+11 | -5.51488e+12 ± 5.25e+11 |

Raw, signed and profile values use the dataset's stored pixel scale. RMSE averages individual map roots within halos and then over halos. Pooled pixel RMSE is in the machine-readable results. The central aperture is radius below two pixels.

## Matched comparisons

| Candidate | Reference | Mean log MAE gain (dex) | Seed-matched gains (433 / 434 / 435) | Halos improved on seed average |
| --- | --- | ---: | --- | ---: |
| Residual CNN | Identity | +0.019095 | +0.018872 / +0.019174 / +0.019239 | 45/45 |
| Residual CNN | Affine | +0.019056 | +0.018833 / +0.019135 / +0.019200 | 45/45 |
| Residual CNN | Accuracy Gaussian | +0.008413 | +0.008190 / +0.008492 / +0.008557 | 45/45 |
| Residual CNN | Structure Gaussian | +0.016850 | +0.016627 / +0.016929 / +0.016994 | 45/45 |
| Direct U-Net | Identity | +0.019920 | +0.020081 / +0.019822 / +0.019859 | 45/45 |
| Direct U-Net | Affine | +0.019881 | +0.020041 / +0.019783 / +0.019819 | 45/45 |
| Direct U-Net | Accuracy Gaussian | +0.009238 | +0.009398 / +0.009140 / +0.009177 | 45/45 |
| Direct U-Net | Structure Gaussian | +0.017676 | +0.017836 / +0.017577 / +0.017614 | 45/45 |
| Direct U-Net | Residual CNN | +0.000826 | +0.001209 / +0.000648 / +0.000620 | 41/45 |
| Residual U-Net | Identity | +0.019564 | +0.019571 / +0.019565 / +0.019557 | 45/45 |
| Residual U-Net | Affine | +0.019525 | +0.019531 / +0.019525 / +0.019518 | 45/45 |
| Residual U-Net | Accuracy Gaussian | +0.008882 | +0.008889 / +0.008882 / +0.008875 | 45/45 |
| Residual U-Net | Structure Gaussian | +0.017319 | +0.017326 / +0.017320 / +0.017312 | 45/45 |
| Residual U-Net | Residual CNN | +0.000469 | +0.000699 / +0.000391 / +0.000319 | 32/45 |
| Residual U-Net | Direct U-Net | -0.000356 | -0.000510 / -0.000257 / -0.000301 | 14/45 |

| Training CDM mass quartile | Validation halos | Identity | Affine | Accuracy Gaussian | Structure Gaussian | Residual CNN | Direct U-Net | Residual U-Net |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 0.096791 | 0.096696 | 0.085664 | 0.095390 | 0.076728 | 0.075890 | 0.075972 |
| 2 | 10 | 0.093597 | 0.093188 | 0.082573 | 0.091513 | 0.073867 | 0.073118 | 0.073614 |
| 3 | 12 | 0.093640 | 0.092952 | 0.083253 | 0.091227 | 0.074784 | 0.073943 | 0.074405 |
| 4 | 11 | 0.092738 | 0.093802 | 0.082528 | 0.089609 | 0.075015 | 0.074150 | 0.074563 |

## Training, verification, and resource use

The U-Nets share a 129,553-parameter backbone. Tensor sizes exclude the batch dimension. The encoder emits 16×100×100 and 32×50×50, and the bottleneck emits 64×25×25. Bilinear upsampling followed by a 3×3 convolution emits 32×50×50 and 16×100×100. Skip concatenation feeds 64×50×50 and 32×100×100 to the decoder blocks, which reduce to 32×50×50 and 16×100×100. A linear 1×1 head emits 1×100×100.

The maximum interior input support is 56×56. This follows the deepest path, expanding an index to the three adjacent indices for each 3×3 convolution, to two source indices for each max-pool, and to the two half-pixel interpolation neighbors at each 2× resize. The contiguous support spans 56 input pixels for each of the four interior stride phases along either axis. The calculation describes possible dependencies with learned weights and active nonlinearities. Skip paths have smaller support, and boundaries reflect. The five-layer CNN has 28,353 parameters and an 11×11 field.

Direct and residual U-Nets share their initial backbone within a seed. The direct linear head uses PyTorch's default Conv2d initialization. The residual head starts with zero weights and bias, and its global skip initializes the reconstructed output to CDM up to conversion round-off. The comparison includes this initialization difference.
At seed 433, the first full-training epoch scored 0.102206 dex for direct and 0.092089 dex for residual. The experiment records both early behavior and the checkpoint selected from the full budget.

| Model | Seed | Best / run epochs | Best log MAE (dex) | Final log MAE (dex) | Last-10-epoch training L1 drop | Train + validate (s) | Peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual CNN | 433 | 58/73 | 0.075378 | 0.075423 | +0.00102 | 87.8 | 1.05 |
| Residual CNN | 434 | 73/88 | 0.075076 | 0.075101 | -0.00028 | 104.7 | 1.53 |
| Residual CNN | 435 | 80/95 | 0.075011 | 0.075482 | +0.00010 | 116.2 | 1.53 |
| Direct U-Net | 433 | 76/91 | 0.074169 | 0.074589 | +0.00073 | 291.7 | 1.57 |
| Direct U-Net | 434 | 60/75 | 0.074428 | 0.074998 | -0.00006 | 238.7 | 1.54 |
| Direct U-Net | 435 | 53/68 | 0.074391 | 0.075101 | +0.00054 | 213.5 | 1.55 |
| Residual U-Net | 433 | 41/56 | 0.074679 | 0.076280 | +0.00357 | 177.2 | 1.53 |
| Residual U-Net | 434 | 31/46 | 0.074685 | 0.075722 | +0.00238 | 142.9 | 1.58 |
| Residual U-Net | 435 | 53/68 | 0.074693 | 0.075908 | +0.00292 | 217.2 | 1.45 |

All runs used float32 Adam with learning rate 0.001, batch size 16, standardized L1, 100 epochs maximum, and patience 15. No augmentation was used. Model initialization and the CPU sampler use the recorded seed. Validation is float64 against the original SIDM values.

All 41 unit tests and both U-Net smoke runs passed before full training. All new runs repeated the eight-row learning check and two smoke epochs with finite gradients. The Phase 4A history still selects epoch 58, and its report records the same validation score as the checkpoint metadata. The previous final-report import failure occurred after checkpoint serialization and reloading. The saved checkpoint SHA-256 agrees with the original run and the tracked Phase 4A files were preserved. An independent CPU check reproduced the archived validation scores within 4.52 × 10⁻⁹ dex per pair.

U-Net backward on the Apple GPU warned that an indexed accumulation has no deterministic implementation in this PyTorch build. Seeds and ordering were fixed. Exact replay and agreement across accelerator backends are outside the verified protocol.
The standalone and embedded seed-433 smoke checks differed by up to 3.53e-04 dex in validation, confirming replay variation on this backend.

## What the run supports

- Direct U-Net mean matched-seed gain against the CNN was +0.000826 dex, with a lower whole-map error in 3/3 matched seeds. Model capacity and topology both changed.
- Residual U-Net mean matched-seed gain against the CNN was +0.000469 dex, with a lower whole-map error in 3/3 matched seeds. Model capacity and topology both changed.
- Residual U-Net had lower whole-map error than direct U-Net in 0/3 matched seeds. Mean residual minus direct log MAE was +0.000356 dex. The head initialization difference limits attribution to the representation alone.
- Direct and residual U-Net central log MAE averaged 0.087946 and 0.073917 dex. The raw σ = 1 Gaussian scored 0.066794 dex. Signed and radial errors above show whether improvements extend beyond the whole-map metric.
- Every run stopped after the prescribed 15-epoch patience window within the 100-epoch budget. The learning curves and final training-loss drop characterize convergence under this schedule.
- Training loss fell over the final ten epochs while final validation error exceeded the best by more than 0.0001 dex for Residual CNN seed 435, Direct U-Net seed 433, Direct U-Net seed 435, Residual U-Net seed 433, Residual U-Net seed 434, Residual U-Net seed 435. This is compatible with validation plateaus, transient instability, or overfitting. These curves alone cannot distinguish them.

## Phase 4C priorities

- Carry forward the Direct U-Net as the best whole-map reference from this comparison. Its mean central log MAE was 0.087946 dex versus 0.066794 for the structure Gaussian. Its annular profile MAE was 2.441e+13 versus 2.094e+13 in stored values. Keep the structure Gaussian in the comparison so that a whole-map gain does not obscure a central or radial loss.
- Run a small head-initialization control by crossing default and zero heads with both target formulations. This would quantify sensitivity to head initialization alongside the role of the global skip.
- Use the shared central errors, mass strata, and signed annular profiles to diagnose the error trade-off. Verify alignment and map conventions with the data provider before interpreting central residuals physically. Keep the test partition reserved while choosing the next protocol.
- Repeat the comparison on other fixed development folds before claiming robustness across halo samples. Three seeds on a single fold measure optimization variability only.

## Reproduction and files

Run from the repository root with a PyTorch environment and the trusted local data. The portable launcher can use `cuda`, `mps`, or `cpu`, and `PYTHON` can select the environment. The local workspace exposed no configured cluster login or scheduler, so this run used the M4 GPU and no scheduler directives were written.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
bash scripts/run_phase4b.sh mps
.venv/bin/python -B -m src.phase4b outputs/training/phase4b-fold1-20261126T125116Z
```

[Per-run results](per_run.json) · [Seed aggregates](aggregate.json) · [Paired halos](paired_halos.json) · [Learning curves](learning_curves.png) · [Radial profiles](radial_profiles.png) · [Case selection](representative_rows.json). The comparative central crops and residual maps are generated locally as `representative_maps.png`.
[Unit test log](unit_tests.log)
[Phase 4A verification](phase4a_review.json)
