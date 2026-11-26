# Research and implementation plan

Determine whether a CDM-to-SIDM0.1 surrogate improves on simple baselines while preserving structures and statistics relevant to the scientific question. The audit, fixed z = 0 split, preprocessing, shared evaluation, classical baselines, and controlled Fold 1 learned-model comparison are complete through Phase 4B.

## Proposed repository structure

| Path | Role and status |
| --- | --- |
| `AGENTS.md`, `README.md`, `PROJECT_PLAN.md` | Project instructions, setup, and research plan |
| `data_loading_example.ipynb` | Existing reference notebook |
| `src/inspect_data.py` | Existing metadata inspection and first-pair plot |
| `src/audit_data.py` | Dataset audit and EDA entry point |
| `src/split_data.py`, `src/preprocessing.py` | Split manifest and train-fitted transformations |
| `src/baselines.py`, `src/evaluate.py` | Classical baseline predictors and shared evaluation |
| `src/models.py`, `src/train.py`, `src/phase4b.py` | Residual CNN, shared compact U-Net, training and comparison entry points |
| `configs/` | Proposed experiment configurations |
| `data/`, `outputs/` | Local dataset and generated reports, manifests, and run artifacts |

Names for future modules are provisional. Add files as each phase needs them.

## 1. Audit the dataset and establish provenance

The read-only audit reproduced 3,324 finite, strictly positive CDM–SIDM0.1 pairs and 1,108 within-snapshot groups with all three projections. The report, error distributions, coverage summaries, and exploratory figures are in `outputs/eda/`. The audit used pooled data for descriptive checks before partitioning.

Resolve or document the following with the dataset provider.

- Pixel quantity and units, field of view and pixel scale, and whether scales are physical or comoving.
- Whether maps are normalized, how to interpret `lensing_norm_*`, and what is needed to recover comparable physical quantities across channels.
- Halo center and projection definitions, whether paired maps are aligned on the same grid, and how matching separations were defined.
- Scope and meaning of `match_id`, `fof_*`, and `idx_combined_*`, including the availability of a merger tree or stable halo identifier across snapshots.
- Definition and units of the mass fields used for stratification and reporting.

The audit verified within-snapshot grouping by `(redshift, match_id)`. Cross-snapshot lineage remains unresolved.

## 2. Define the evaluation split and preprocessing

### 2A. Partition the z = 0 experiment

Use CDM+baryons as input and SIDM0.1+baryons as the target at z = 0. Include rows with both mask entries true and finite, strictly positive pixels throughout both maps. Apply no matching-separation cut. Verify 849 eligible pairs and 283 groups keyed by `(redshift, match_id)`, with matching CDM FoF identifiers and exactly one row per projection label 0, 1, and 2. Stop on a discrepancy with the audited dataset.

Assign entire groups to approximately 80% development and 20% held-out test with seed 433. Balance on the recorded CDM-side `log10_M200_cdm` by sorting groups by mass and match ID, dividing the ranks into near-equal blocks, and sampling one test group per block. Within development, assign distinct random fold labels in each successive mass-ordered block of up to five groups. Every development group receives one of five fixed folds.

The frozen manifest at `outputs/splits/z0_manifest.json` records 226 development groups and 57 test groups, along with the dataset fingerprint, split ID, row assignments, and mass summaries. Use all five development rotations when grouped cross-validation is needed. Keep the test partition held out through development. This protocol covers held-out groups at z = 0. A pooled multi-redshift protocol requires separate review and verified halo lineage.

### 2B. Define and validate preprocessing

Use Fold 1 for validation (135 pairs in 45 groups) and Folds 2–5 for training (543 pairs in 181 groups) for initial development. The command `.venv/bin/python -B -m src.preprocessing` reads the frozen manifest and writes the fitted transform and numerical verification to `outputs/preprocessing/`. For another validation fold, refit using only the remaining development folds.

Compute the global mean and population standard deviation in float64 from training CDM log₁₀ pixels. Apply the same transform to CDM and SIDM maps with finite, strictly positive pixels. Use no epsilon, clipping, or per-image scaling. The residual is standardized SIDM minus standardized CDM. Add standardized CDM back before inversion. Use float32 representations by default and invert in float64. Precision checks compare against float64 on training CDM and SIDM maps and cover direct and residual reconstruction.

Inversion returns values on the stored scale. Map units, simulation normalization, pixel scale, centering, alignment, and cross-snapshot lineage remain unresolved. Use validation for future method selection and reserve the test partition for review of the frozen protocol.

### 2C. Use shared evaluation

Score predictions against original stored SIDM targets in float64. The primary metric averages image log₁₀ MAE over projections within each halo, then over halos. Report raw and log errors, signed bias, and radial and central diagnostics. Use fixed training-group CDM mass quartiles. Treat array-centered annuli in pixel units as provisional.

## 3. Establish classical baselines

Compare identity, Gaussian smoothing in stored and log₁₀ domains, and a training-only log₁₀ affine fit. Select Gaussian width by the primary metric on the same Fold 1 validation rows used by every method. Record candidate scores, paired halo changes, and the central-region trade-off in [the baseline report](outputs/baselines/findings.md). The test partition stays held out.

## 4. Evaluate a lightweight residual CNN

Phase 4A added log₁₀ Gaussian widths of 4, 5, 6, and 8 pixels to the frozen Fold 1 comparison. Log₁₀ σ = 3 remained the accuracy reference, and raw-space σ = 1 served as the structure reference.

The five-layer residual CNN has 28,353 parameters and an 11 × 11 pixel receptive field. It predicts a standardized residual and reconstructs a stored-scale SIDM map through the frozen inverse transform. With seed 433, Adam, and validation-based early stopping, epoch 58 of 73 achieved 0.075378 dex halo-averaged log₁₀ MAE. The accuracy Gaussian achieved 0.083568 dex. The structure Gaussian had lower central and annular errors than the CNN. The [Phase 4A report](outputs/training/phase4a-fold1-20261126T120012382701Z/findings.md) records numerical checks, full validation metrics, and the structure trade-off. The test partition remains held out.

## 5. Compare direct and residual U-Nets

Phase 4B completed both 129,553-parameter U-Nets and the lightweight residual CNN at seeds 433–435 on frozen Fold 1. The comparison retained the Phase 4A CNN checkpoint at seed 433. Direct and residual U-Nets used the same backbone and different output initialization. Both U-Nets reduced whole-map log₁₀ MAE versus the CNN at every matched seed. Three-seed means were 0.074329 dex for direct U-Net, 0.074686 dex for residual U-Net, and 0.075155 dex for the CNN. Residual U-Net had the lowest mean central and annular errors among learned models. The structure Gaussian still had lower central and annular errors.

The [Phase 4B findings](outputs/training/phase4b-fold1-20261126T125116Z/findings.md) record per-seed budgets and diagnostics. Phase 4C should address the head-initialization difference and the central-error trade-off on development data. The test partition remains reserved.

## 6. Compare methods and evaluate physical fidelity

Evaluate the frozen methods on identical test pairs. Compare paired errors against the classical baselines, include uncertainty at the halo or lineage group level, and show performance by mass and redshift where sample sizes support it. Consider pixel error, radial profiles, aperture statistics, and spatial power spectra. Tie radial and spectral scales to the verified grid conventions. Interpret aperture sums as physical masses only when the pixel quantity and normalization justify that conversion. Report failure cases and trade-offs between pixel accuracy and structural fidelity.

## 7. Record and report the experiments

Preserve run settings, split identifiers, software versions, metric code, and outputs needed to reproduce the comparisons. Report which baselines each model improves on, the size and uncertainty of the improvement, and the scope of any physical claims.

## Review checkpoints

- Review the proposed dataset audit before implementation begins.
- Approve the generalization setting and grouping strategy, especially any fallback if cross-redshift halo lineage is unavailable, before freezing splits.
- Agree on the map representation, physical interpretation, and criteria for improvement before committing to the baseline and model comparison protocol.
