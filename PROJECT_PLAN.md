# Research and implementation plan

Determine whether a CDM-to-SIDM0.1 surrogate improves on simple baselines while preserving structures and statistics relevant to the scientific question. The current checkpoint is repository inspection and documentation. The next implementation stage is a reproducible dataset audit.

## Proposed repository structure

| Path | Role and status |
| --- | --- |
| `AGENTS.md`, `README.md`, `PROJECT_PLAN.md` | Project instructions, setup, and research plan |
| `data_loading_example.ipynb` | Existing reference notebook |
| `src/inspect_data.py` | Existing metadata inspection and first-pair plot |
| `src/audit_data.py` | Proposed dataset audit and EDA entry point |
| `src/split_data.py`, `src/preprocessing.py` | Proposed split manifest and train-fitted transformations |
| `src/baselines.py`, `src/evaluate.py` | Proposed baseline predictors and shared evaluation |
| `src/models.py`, `src/train.py` | Proposed direct and residual U-Nets and training entry point |
| `configs/` | Proposed experiment configurations |
| `data/`, `outputs/` | Ignored local dataset and generated reports, manifests, and run artifacts |

Names for future modules are provisional. Add files as each phase needs them.

## 1. Audit the dataset and establish provenance

Add a read-only audit script with a dataset path and output directory. Load the pickle once and scan basic slices in bounded batches. Save a compact, machine-readable summary and exploratory figures under `outputs/`. Reproduce mask coverage, finite-pixel counts, and the 1,108 observed within-snapshot projection groups. Report distributions of map values and CDM–SIDM0.1 differences, including zeros and negative values, with coverage by redshift, projection, and `log10_M200`. Examine pairing, duplicate keys, and candidate lineage fields. Keep this pre-split audit descriptive and use training data for subsequent transform development.

Resolve or document the following with the dataset provider.

- Pixel quantity and units, field of view and pixel scale, and whether scales are physical or comoving.
- Whether maps are normalized, how to interpret `lensing_norm_*`, and what is needed to recover comparable physical quantities across channels.
- Halo center and projection definitions, whether paired maps are aligned on the same grid, and how matching separations were defined.
- Scope and meaning of `match_id`, `fof_*`, and `idx_combined_*`, including the availability of a merger tree or stable halo identifier across snapshots.
- Definition and units of the mass fields used for stratification and reporting.

Deliver the audit report, data-quality findings, and a recommendation for valid group keys and eligible rows. The existing keys establish within-snapshot grouping. Until cross-snapshot lineage is resolved, a pooled split cannot establish independence of haloes across redshifts.

## 2. Define the evaluation split and preprocessing

### 2A. Partition the z = 0 experiment

Use CDM+baryons as input and SIDM0.1+baryons as the target at z = 0. Include rows with both mask entries true and finite, strictly positive pixels throughout both maps. Apply no matching-separation cut. Verify 849 eligible pairs and 283 groups keyed by `(redshift, match_id)`, with matching CDM FoF identifiers and exactly one row per projection label 0, 1, and 2. Stop on a discrepancy with the audited dataset.

Assign entire groups to approximately 80% development and 20% held-out test with seed 433. Balance on the recorded CDM-side `log10_M200_cdm` by sorting groups by mass and match ID, dividing the ranks into near-equal blocks, and sampling one test group per block. Within development, assign distinct random fold labels in each successive mass-ordered block of up to five groups. Every development group receives one of five fixed folds.

Run `.venv/bin/python -m src.split_data` from the repository root to generate `outputs/splits/z0_manifest.json`. It records the dataset fingerprint, split configuration, group and row assignments, and group-level mass and count summaries. For rapid experiments, select a development fold for validation and use the other four for training. Use all five rotations when grouped cross-validation is needed. Keep the test partition held out through development. This protocol covers held-out groups at z = 0. A pooled multi-redshift protocol requires separate review and verified halo lineage.

### 2B. Define and validate preprocessing

Use training data to choose and fit any transform, clipping thresholds, or scaling statistics. Validate how transformations invert back to stored values and document any information lost to clipping. Define how to represent direct predictions and residuals on a common scale. Use validation for method selection and keep test results sealed until the protocol is frozen.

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
