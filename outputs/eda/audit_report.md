# BAHAMAS CDM–SIDM0.1 dataset audit

## Verified observations

- Audited the trusted local pickle `bahamas_matched.pkl` (SHA-256 `f86c16868f4b5e42e0c73c802b1f2961cf3bcf3d476f6d8c7fd2dde8ac0b735c`). The array shape is `(3594, 4, 100, 100)`, the dtype is `float64`, and its in-memory payload is 1.071 GiB.
- Channels in order: CDM+baryons, SIDM0.1+baryons, SIDM0.3+baryons, SIDM1+baryons. The metadata labels the image quantity as “total mass (channel 0)”. Physical conventions require provider confirmation.
- The mask selects **3,324 pairs** in **1,108 within-snapshot groups**. Both counts match the reference inspection.
- The CSV retains all original zero-based row indices. The mask excludes 270 rows and nonfinite pixels exclude 0 more. 3,324 pairs enter stored-value metrics and profiles.
- The mask flags 672 map slots as absent. 0 absent slots contain any non-NaN pixels. 0 present slots are entirely NaN. There are 0 mask/model-count disagreements and 0 model-specific metadata presence disagreements.

| Channel | NaN | Inf | Zero | Finite negative |
| --- | ---: | ---: | ---: | ---: |
| cdm | 0 | 0 | 0 | 0 |
| sidm0.1 | 0 | 0 | 0 | 0 |

### Grouping and coverage

| Redshift | Source rows | Mask-selected pairs | Finite pairs | Groups with finite pairs | Group log₁₀ M200 (min / median / max) | Median group MAE |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 897 | 849 | 849 | 283 | 14.03 / 14.57 / 15.47 | 2.263e+13 |
| 0.125 | 903 | 834 | 834 | 278 | 14.1 / 14.53 / 15.45 | 2.244e+13 |
| 0.25 | 888 | 831 | 831 | 277 | 14.07 / 14.48 / 15.3 | 2.157e+13 |
| 0.375 | 906 | 810 | 810 | 270 | 14.08 / 14.43 / 15.25 | 2.025e+13 |

- Exactly one each of projections 0, 1, and 2 appears in 1,108 groups. There are 0 duplicate group/projection rows.
- 0 groups contain multiple `fof_cdm` values. 0 `(redshift, fof_cdm)` keys map to multiple match IDs. 0 `idx_combined_cdm` values occur on more than one masked pair row.
- 3,324 pair rows have a redshift-prefixed match ID with a numeric suffix. In 3,324 pair rows the suffix equals `fof_cdm`.
- Across projections, `log10_M200` varies in 0 groups and SIDM0.1 separation varies in 0 groups. Group coverage uses the mean of the recorded projection metadata where applicable.

| Field | Distinct values | Values in multiple redshifts |
| --- | ---: | ---: |
| `match_id` | 1108 | 0 |
| `match_id_suffix` | 300 | 298 |
| `fof_cdm` | 300 | 298 |
| `idx_combined_cdm` | 3324 | 0 |
| `fof_sidm0.1` | 301 | 298 |
| `idx_combined_sidm0.1` | 3324 | 0 |

## Quantitative findings

### Identity error and pixel differences

Identity copies the CDM map. Signed difference is SIDM0.1 minus CDM. Stored-value metrics use all pixels of a finite pair. Log₁₀ metrics use pixels strictly positive in both maps, with no floor. 3,324 pairs have full log overlap, 0 have partial overlap, and 0 have none. SD uses the population convention.

| Per-pair metric | N | Mean | Median | SD | P05 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE | 3324 | 2.359e+13 | 2.165e+13 | 8.459e+12 | 1.412e+13 | 3.918e+13 |
| RMSE | 3324 | 6.12e+13 | 5.794e+13 | 1.699e+13 | 3.929e+13 | 9.295e+13 |
| Log₁₀ MAE (dex) | 3324 | 0.09634 | 0.09419 | 0.01578 | 0.07545 | 0.1252 |
| Log₁₀ RMSE (dex) | 3324 | 0.1454 | 0.144 | 0.02022 | 0.1162 | 0.181 |

The fixed-seed pixel sample contains 850,944 locations (256 per included pair, sampled without replacement). Signed and absolute differences have medians [P05, P95] of -2.595e+11 [-5.028e+13, 5.04e+13] and 8.078e+12 [5.504e+11, 9.057e+13] in stored values. The exact mean signed difference across included pairs is -3.51e+11. The [pixel difference figure](pixel_differences.png) shows both empirical distributions.

Projection coverage and pair MAE medians by label are 0: 1108 pairs, median MAE 2.183e+13, 1: 1108 pairs, median MAE 2.156e+13, 2: 1108 pairs, median MAE 2.165e+13. Group-level pooled Spearman ρ with stored-value MAE is 0.7482 for mass and 0.285 for separation. With log₁₀ MAE, the corresponding ρ values are -0.3134 and 0.4749. See [error coverage](error_coverage.png) for the observed scatter and [the JSON](audit_summary.json) for quartile tables, all four errors, and within-redshift rank correlations.

The [representative maps](representative_pairs.png) show pairs nearest the fifth, fiftieth, and ninety-fifth MAE percentiles by rank and seeded random representatives across redshift and mass ranges. The map colors share the pooled P01–P99 log₁₀ range. Difference colors share symmetric limits from P99 of absolute log₁₀ differences. Those limits apply only to the displayed colors.

### Exploratory radial profiles

Annuli are 2 pixels wide, centered at array coordinate (49.5, 49.5) for both maps. Radii below 50 pixels avoid truncation by the square boundary. First average stored values over pixels in each annulus, then average the available projections within each group. The plotted center and bands represent the median and interquartile range across groups. Differences are computed within groups before taking quantiles.

The median paired group difference is -7.72e+13 in the 0–2 pixel annulus, with an interquartile range of [-1.747e+14, 2.043e+13]. The median is -3.515e+11 in the 48–50 pixel annulus. See [radial profiles](radial_profiles.png) for variation across all annuli. These are annular means of stored values.

## Possible interpretations

- The mass association changes sign between stored-value and log₁₀ MAE. The error scale can affect which mass ranges dominate a comparison. The reported associations are descriptive. Correlated projections and possible cross-snapshot relatives limit independence.
- Numeric reuse in candidate identifier fields could reflect catalog numbering. The observed reuse provides no validated cross-snapshot lineage. Provisional radial differences may also reflect normalization or registration conventions, so physical interpretation is pending.

## Unresolved scientific questions

- Confirm the map quantity and units, field of view, physical or comoving pixel scale, and the role of `lensing_norm_*` with the provider.
- Confirm halo centering, projection geometry, grid alignment, the matching-separation definition, and the definition and units of the recorded mass fields.
- Establish which catalog fields are persistent and whether a merger tree or stable lineage key is available.

## Recommended next decisions

- If physical lineage remains unverified, review a single-snapshot first experiment at `z=0`, which has the largest coverage (283 groups). Keep every projection of each verified within-snapshot group together. Report the resulting scope as generalization to eligible held-out groups at that snapshot. Consider balancing the split across CDM-side mass strata, subject to confirmation of the mass field. Approve the snapshot, split proportions, and mass coverage checks before writing a manifest.
- If a validated lineage key is available, consider all four snapshots with train, validation, and test assignments at lineage level. An entire-redshift holdout measures redshift transfer, with potential halo overlap unless lineages are also held out. Review the intended generalization claim before choosing either protocol.
- Consider mean group log₁₀ MAE as the primary pixel metric if the intended objective is proportional map fidelity. Report stored-value MAE and RMSE and mass-stratified results alongside it. Approve the representation, primary metric, matching eligibility, and physical diagnostics before tuning.
- Fit any learned preprocessing on training data and tune the smoothing baseline on validation groups. Compare all frozen methods on the same test pairs. Average paired metric differences across projections within each group and resample whole groups or validated lineages for uncertainty.

Reproduce from the repository root with `.venv/bin/python src/audit_data.py`. The JSON records the input fingerprint, versions, seed, selected rows, and numerical summaries.
