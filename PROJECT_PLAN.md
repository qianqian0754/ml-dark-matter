# Research and implementation plan

Determine whether a CDM-to-SIDM0.1 surrogate improves on simple baselines while preserving structures and statistics relevant to the scientific question. The dataset audit, fixed z = 0 split, and preprocessing verification are complete through Phase 2B.

## Proposed repository structure

| Path | Role and status |
| --- | --- |
| `AGENTS.md`, `README.md`, `PROJECT_PLAN.md` | Project instructions, setup, and research plan |
| `data_loading_example.ipynb` | Existing reference notebook |
| `src/inspect_data.py` | Existing metadata inspection and first-pair plot |
| `src/audit_data.py` | Dataset audit and EDA entry point |
| `src/split_data.py`, `src/preprocessing.py` | Split manifest and train-fitted transformations |
| `src/baselines.py`, `src/evaluate.py` | Proposed baseline predictors and shared evaluation |
| `src/models.py`, `src/train.py` | Proposed direct and residual U-Nets and training entry point |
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

Compute the global mean and population standard deviation in float64 from training CDM log₁₀ pixels. Apply the same transform to CDM and SIDM maps with finite, strictly positive pixels. Use no epsilon, clipping, or per-image scaling. The residual is standardized SIDM minus standardized CDM. Add standardized CDM back before inversion. Use float32 representations by default and invert in float64. Precision checks compare against float64 using training CDM maps.

Inversion returns values on the stored scale. Map units, simulation normalization, pixel scale, centering, alignment, and cross-snapshot lineage remain unresolved. Use validation for future method selection and reserve the test partition for review of the frozen protocol.

## 3. Establish identity and Gaussian smoothing baselines

Use the CDM map directly for identity. Define the domain and boundary handling for Gaussian smoothing, tune its width on validation pairs using the agreed metric, and document the search. Evaluate both methods through the same code and on the same pairs. Freeze the primary metric, physical diagnostics, and baseline selection rule before model comparisons.

## 4. Train the direct U-Net

Implement a standard single-input, single-output U-Net for CDM-to-SIDM0.1 regression. Verify tensor shapes, reconstruction to evaluation space, and a small training smoke test before running full experiments. Record architecture, loss, optimizer, seed, checkpoint selection, and data configuration.

## 5. Train the residual U-Net

Use a comparable U-Net to predict the SIDM0.1 minus CDM difference in the agreed common space and add it back to the CDM input. Keep split, model capacity, training budget, and tuning procedure comparable to the direct U-Net where practical. Record differences required by the residual formulation.

## 6. Compare methods and evaluate physical fidelity

Evaluate the frozen methods on identical test pairs. Compare paired errors against both baselines, include uncertainty at the halo or lineage group level, and show performance by mass and redshift where sample sizes support it. Consider pixel error, radial profiles, aperture statistics, and spatial power spectra. Tie radial and spectral scales to the verified grid conventions. Interpret aperture sums as physical masses only when the pixel quantity and normalization justify that conversion. Report failure cases and trade-offs between pixel accuracy and structural fidelity.

## 7. Record and report the experiments

Preserve run settings, split identifiers, software versions, metric code, and outputs needed to reproduce the comparisons. Report which baselines each model improves on, the size and uncertainty of the improvement, and the scope of any physical claims.

## Review checkpoints

- Review the proposed dataset audit before implementation begins.
- Approve the generalization setting and grouping strategy, especially any fallback if cross-redshift halo lineage is unavailable, before freezing splits.
- Agree on the map representation, physical interpretation, and criteria for improvement before committing to the baseline and model comparison protocol.
