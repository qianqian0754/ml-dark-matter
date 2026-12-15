# Frozen final experiment

The scientific scope is fixed for consolidation. Four development rows and the fifth method’s predictions are verified. The five-method development report and the final all-redshift held-out evaluation are pending. The source research project remains the system of record.

## Prediction task and registry

A single finite, strictly positive CDM projected total-mass map `1 × 100 × 100` produces three strictly positive native linear-density maps `3 × 100 × 100`, in the order **0.1, 0.3, 1.0 cm²/g**. CDM and SIDM include baryons. Fit statistics and spatial coordinates derived from the image or its grid are allowed. The predictor receives one projection at a time. External halo mass, redshift, halo/projection IDs and other views are outside the model input contract. Grouping and reporting may use metadata. [Source channel order](../unified_darkmatter_all_redshifts/dmbench/io.py) · [Forecast schema](../unified_darkmatter_all_redshifts/dmbench/stage6/final_cv/archives.py)

| Main display name | Frozen ID | Role | Development evidence |
|---|---|---|---|
| Identity | `identity` | Null baseline | Verified Final CV OOF archive and final metrics |
| Simple Function | `simple_function` | Signed additive analytical radial baseline | Five verified historical all-redshift OOF arrays. Unified scoring pending |
| Random Forest | `rf` | Classical ML baseline | Verified `random_forest` source archives and final metrics |
| U-Net | `matched-unet` | Fit-matched neural baseline | Verified epoch-30 checkpoints, OOF arrays and final metrics |
| PADT-Net | `padt-radial` | Proposed physics-guided neural method | Verified epoch-30 checkpoints, OOF arrays and final metrics |

`p4`, `radial-expert` and the nominated PADT ablations support scientific comparisons in the supplement. The completed 29-model benchmark is the frozen research record. Its reconstruction selection was Matched U-Net, and its balanced selection was `NO_QUALIFIED_MODEL` at all three tolerances. PADT-Net’s place in the paper follows its design and radial performance. [Model details](FINAL_MODEL_SPEC.md) · [Results and selection](FINAL_RESULTS_INVENTORY.md)

## Frozen data and split

Retain a projection only when all four channel masks are true, all map pixels are finite and positive, and redshift is finite. Assert a complete `[0,1,2]` projection triplet per `(redshift, match_id)` snapshot halo. Source has 3,594 rows, of which 3,126 remain. The split uses seed 433, grouping before splitting. It sorts halos by `(CDM mass, halo ID)`, selects one held-out halo per nearly equal mass-rank block and permutes the five development labels within consecutive groups of up to five remaining halos. Use archived row IDs and assignments. CDM mass is used for balancing and metadata checks. [Data preparation](../unified_darkmatter_all_redshifts/dmbench/data.py) · [Source filter audit](../unified_darkmatter_all_redshifts/docs/data_audit.json)

| Redshift | All halos / projections | Development | Held-out |
|---:|---:|---:|---:|
| 0 | 265 / 795 | 219 / 657 | 46 / 138 |
| 0.125 | 263 / 789 | 203 / 609 | 60 / 180 |
| 0.25 | 261 / 783 | 204 / 612 | 57 / 171 |
| 0.375 | 253 / 759 | 208 / 624 | 45 / 135 |
| **Total** | **1,042 / 3,126** | **834 / 2,502** | **208 / 624** |

Snapshot grouping establishes isolation of the three projections. Cross-redshift halo lineage remains unknown. Earlier exploratory CDM/SIDM0.1 metrics cover all 624 current held-out projections. At redshift zero, 31 of the current held-out halos were in the earlier formal development/refit set, and 15 were scored as its test set. The present partition provides an internal held-out evaluation of the frozen all-redshift fits. [Exposure audit and evidence](FINAL_RESULTS_INVENTORY.md#historical-test-exposure)

| Outer | Neural fit folds | Neural monitor | Fit / monitor / outer projections |
|---:|---|---:|---:|
| 0 | 1, 2, 3 | 4 | 1,503 / 501 / 498 |
| 1 | 2, 3, 4 | 0 | 1,503 / 498 / 501 |
| 2 | 0, 3, 4 | 1 | 1,500 / 501 / 501 |
| 3 | 0, 1, 4 | 2 | 1,500 / 501 / 501 |
| 4 | 0, 1, 2 | 3 | 1,500 / 501 / 501 |

RF and Simple Function fit all four non-outer development folds (2,004 projections for outer 0, 2,001 otherwise). Identity is parameter-free. For both neural methods use fold-specific fit-only normalization and the fixed epoch-30 spatial checkpoints. PADT radial pretraining and the transfer decision may use the explicitly separate monitor as described in the model specification. The outer fold contributes neither training data nor fitted preprocessing, checkpoint selection or transfer decisions. The recorded plans, role hashes and map guard attest development-only use in the audited fits. [Final CV protocol](../unified_darkmatter_all_redshifts/dmbench/stage6/final_cv/protocol.py) · [Historical split](../unified_darkmatter_all_redshifts/dmbench/data.py)

## Primary scores and reduction

Use `Evaluation.compare`, `frequency`, `reduce_halos`, and `Bootstrap` in [final_benchmark/metrics.py](../unified_darkmatter_all_redshifts/dmbench/final_benchmark/metrics.py). In the formulas below, `X` is CDM, `Y_s` is SIDM truth, `P_s` is prediction, `A_k` is the pixel mean in annulus `k`, `C` is the pixel mean in the core, and `E_s = log10(P_s) − log10(Y_s)`.

| Score | Per-projection calculation | Unit |
|---|---|---|
| Log MAE | Mean pixel `abs(E_s)` | dex |
| LF-MAE | Mean pixel `abs(G(E_s))` | dex |
| HF-MAE | Mean pixel `abs(float32(E_s) − G(E_s))` | dex |
| Radial Change MAE | `100 × mean_k(abs(A_k(P_s) − A_k(Y_s)) / A_k(X))` | percentage points |
| CC-MAE | Mean absolute error of the two adjacent signed contrasts of `100 × (1 − C(P_s)/C(X))` versus truth. Differences are `0.3−0.1` and `1.0−0.3` | percentage points |

`G` is SciPy’s separable spatial Gaussian on the float32 residual, with sigma 2 px, radius 8 px and `reflect` boundary. LF/HF pixel means accumulate in float64. Native inputs and Log MAE/radial calculations use float64. Radial bins have 2 px width within `r < 50`, from center `(49.5,49.5)`. The core is `r < 2`. All pixels contribute to the first three scores. Annular and central calculations are within their masks. Four spatial scores are available by cross-section. CC-MAE joins the three channels per projection. It has no single-cross-section form. [Log and annular implementation](../unified_darkmatter_all_redshifts/dmbench/stage5/experiment.py) · [Geometry](../unified_darkmatter_all_redshifts/dmbench/geometry.py) · [Frozen config](../unified_darkmatter_all_redshifts/configs/dm_final_benchmark_v1.json)

Mean spatial scores weight the three cross-sections equally, then the three projections equally within each snapshot halo, then halos equally. The overall mean pools the halo rows across all five outer folds. All models must have the same complete triplets. Shape mismatches, missing rows and nonfinite or nonpositive maps are errors. Preserve exact frozen redshift and cross-section strata. A paired difference uses aligned halo rows (candidate minus reference), 1,000 shared bootstrap resamples, NumPy `default_rng` seed 2026, percentile bounds 2.5 and 97.5. The intervals condition on the fitted models. [Strict halo pooling](../unified_darkmatter_all_redshifts/dmbench/stage6/final_cv/report.py) · [Evaluation and comparisons](../unified_darkmatter_all_redshifts/dmbench/final_benchmark/evaluate.py)

## Evaluation policy and change control

The development task is to score the preserved Simple Function predictions with the existing evaluator and publish the four verified rows alongside it. The recommended later held-out protocol is one uniform five-member CV ensemble policy for fitted models, with Identity evaluated once. Pin the member lists, fit/monitor rows, transforms, checkpoint hashes, aggregation rule and artifact identities before opening any held-out targets. Publish CDM-only predictions first. Use the same five scores and halo bootstrap on the 208 held-out halos in a separate report. [Protocol, gates and resources](FINAL_EXECUTION_PLAN.md)

Frozen change control prohibits new architectures or objectives, search, alternate splits or channel ordering, metadata conditioning, altered loss weights or score definitions, silent checkpoint substitutions, post-test model selection, and overwriting existing results. Historical exploratory metrics may appear in referenced evidence with their original scope. Main benchmark columns are restricted to the five above.
