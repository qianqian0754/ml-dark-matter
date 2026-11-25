# Fold 1 classical baseline comparison

All methods used the same 135 validation pairs in 45 halo groups. The fit and numerical verification used training rows. This comparison is for development and method selection.

| Method | Log₁₀ MAE (dex) | Mean log₁₀ RMSE (dex) | Raw MAE | Mean raw RMSE | Signed bias | Annular profile MAE | Central log₁₀ MAE (dex) | Central signed error | Reduction vs B0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.09425 | 0.143178 | 2.47497e+13 | 6.38066e+13 | 3.68387e+10 | 2.26206e+13 | 0.0776781 | 1.45086e+14 | 0.00% |
| B1 | 0.0835677 | 0.12289 | 2.07762e+13 | 5.71487e+13 | -5.46249e+12 | 4.75722e+13 | 0.2548 | -6.77445e+14 | 11.33% |
| B2 | 0.0942106 | 0.141348 | 2.46875e+13 | 6.14637e+13 | -5.87058e+12 | 3.26302e+13 | 0.0818313 | -1.46457e+14 | 0.04% |

Metrics use the original stored targets in float64. Signs are prediction minus target. The primary score is the mean of per-image log₁₀ MAE over projections per halo and then across halos. The RMSE columns average per-image roots in the same order. For comparison, pooled log₁₀ RMSE for B0, B1, and B2 is 0.144507, 0.124389, 0.142589 dex. Central errors use the annulus at radius < 2 pixels.

## Method selection

- B0 copies the original CDM map. Both sigma-zero candidates reproduced B0 exactly.
- B1 selected log10 space at σ = 3 pixels with half-sample reflection. Smoothing serves as a phenomenological baseline. The candidate file records all 12 runs and the configuration states the tie rule.
- B2 fit a = 0.941696184 and b = 0.803532414 on 5,430,000 training pixels. It minimizes squared log error in training, while validation ranks methods by group-averaged log absolute error.

## Paired changes and mass coverage

| Method | Groups improved | Mean paired improvement (dex) | Median | P25–P75 | Validation seconds |
| --- | ---: | ---: | ---: | --- | ---: |
| B0 | 0 | 0 | 0 | 0–0 | 0.0894 |
| B1 | 45 | 0.0106822 | 0.0107182 | 0.00978038–0.0115853 | 0.1370 |
| B2 | 20 | 3.93802e-05 | -8.99637e-05 | -0.000584774–0.00123549 | 0.0676 |

The training CDM mass cutoffs are 14.4870, 14.5720, 14.7170 in the recorded log₁₀ mass field. The validation group counts and primary scores per stratum are below.

| Quartile | Groups | B0 (dex) | B1 (dex) | B2 (dex) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12 | 0.096791 | 0.085664 | 0.096696 |
| 2 | 10 | 0.093597 | 0.082573 | 0.093188 |
| 3 | 12 | 0.093640 | 0.083253 | 0.092952 |
| 4 | 11 | 0.092738 | 0.082528 | 0.093802 |

## Interpretation and limitations

- B1 had the lowest primary error on this validation fold. The selected Gaussian width was at the upper edge of the prespecified grid. These validation comparisons support method selection.
- B1 central log₁₀ MAE was 0.2548 dex (B0 0.0777 dex). Its central signed error was -6.774e+14 in stored values. Whole-map and central-region errors describe different aspects of the prediction.
- Radial diagnostics use the provisional array midpoint and 2-pixel annuli below 50 pixels. The simulation normalization, units, pixel scale, and alignment remain unresolved. Stored-value errors and annular means support comparison on this grid.
- The protocol covers z = 0 and the frozen Fold 1 validation set. Test targets were held out.

[Radial profiles](radial_profiles.png) · [Paired changes and mass coverage](group_comparison.png) · [Configuration](configuration.json) · [All smoothing candidates](gaussian_candidates.json)
