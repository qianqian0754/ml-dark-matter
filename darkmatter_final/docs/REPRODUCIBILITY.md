# Reproducibility and execution status

The [README](../README.md) gives the executable quick start and formal development commands. For a fresh checkout, install `requirements.txt` in a Python 3.11+ virtual environment on a wheel-supported platform. The verified local runtime was Python 3.12.11 on macOS arm64, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, Joblib 1.6.0, PyTorch 2.15.0 and Matplotlib 3.11.2. The dependency file gives supported ranges. Pin the tested versions where the target platform offers these builds. [Python](https://www.python.org/) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) · [scikit-learn](https://scikit-learn.org/) · [Joblib](https://joblib.readthedocs.io/en/stable/) · [PyTorch](https://pytorch.org/) · [Matplotlib](https://matplotlib.org/)

## Execution and resource requirements

- Prepare data, run EDA, fit Simple Function or RF, generate predictions and score on CPU. RF uses four estimator workers. A prepared development cache occupies about 0.76 GiB. The raw file occupies about 1.07 GiB. Reserve extra space for atomic writes and compressed predictions. One complete double-precision OOF prediction set has about 0.56 GiB of native density payload before compression.
- Formal neural fitting requires compatible PyTorch CUDA wheels and a CUDA device with native BF16. It uses batch size 16, four compute threads and 30 epochs for both the spatial and radial pretraining stages. Training stores one atomic resumable snapshot with optimizer and random generator state and publishes the strict selected checkpoint. The higher-cost runs are 200-tree RF, five folds of neural fitting and the 22 configured investigation entries. Formal runtimes on a new GPU have not been measured.
- Archive replay accepts the pinned read-only checkout and verified artifact bundles. It reruns the original receipt checks and publishes into a disjoint output directory. The paper export is 3.1 MB and the full local benchmark/figures/report publication uses 87 MiB. [Artifact retrieval](SOURCE_AND_ARTIFACTS.md)

## Validation performed

| Check | Result |
|---|---|
| Actual raw development preparation, data verification and EDA | 2,502 native density rows matched the verified byte stream. EDA generated 6 CSV tables and 3 PDF/PNG pairs. |
| Standalone automated suite | 4 passed, 0 failed, 0 skipped. CPU smoke on a copied package with no sibling checked CLI, data fixture, all five fits, strict checkpoint reload, positive linear predictions, evaluation and resumption. |
| Five-fold synthetic workflow | The isolated CLI fit, predicted and scored all five model IDs across all five folds. Verified 25 model-fold rows, 60 model-halo rows and 180 model-projection rows. These are smoke results. |
| Actual fitted-artifact evaluation | A fresh Simple Function fit on four real development folds produced 498 fold-0 predictions and a correctly scoped benchmark with 166 snapshot halos. |
| Original-to-final equivalence suite | 5 passed, 0 failed, 0 skipped. Exact split, original/new operations in the same runtime, RF features/decoding, strict neural weights, loss functions, metrics, halo aggregation and bootstrap. |
| Historical regression suite | 126 passed, 0 failed, 0 skipped. |
| Formal publication replay | All five development folds verified. Four full-precision source rows preserved and Simple Function re-scored from the five saved archives. The full source inventory includes 29 forecast methods; the main publication uses the five frozen methods. |
| Mac archived checkpoint inference | Fold 0, original rows 9, 13 and 20. Maximum absolute log-density difference from the verified archive was 2.0063e-6 dex for U-Net and 3.5016e-6 dex for PADT-Net. |
| Recomputed CPU fit statistics versus archived values | Maximum absolute differences across checked folds were 6.828e-8 for radial feature means, 4.841e-8 for their scales, 3.386e-14 for log-CDM standard deviation and 4.768e-7 for the loss references. The empirical priors matched exactly. |
| Analytical and annular checks | Fold-0 Simple Function predictions match archived values within a maximum relative difference of 4.44e-16. PADT’s hard annular reprojection differed by 1.91e-6 native density units in the single-precision fixture. The double-precision algebra was tested separately. |

The new formal training entry points were tested at the fit-to-inference level using explicitly labelled synthetic fixtures. They retain the original configuration for a future CUDA run. No 30-epoch neural jobs, formal RF fits or ablation fits were launched in the consolidation. Held-out inference, evaluation and target access remain deferred.

## Outputs and restart

- `fit` records fit, monitor and outer IDs, configuration, runtime, source identity, fit statistics, model artifact, selection and training history where applicable. A compatible snapshot resumes at the next incomplete epoch. A completed fit is checksum-verified.
- `infer` uses the fitted directory and CDM inputs from the requested fold. It verifies the model, checkpoint, statistics, split and source identities and writes a compressed atomic NPZ with original ordered row IDs and named channels. A row-limited diagnostic cannot be used as a complete fold.
- `cross-validate` writes `fits/<model>/foldN`, `predictions/<model>/foldN` and `scores/<scope>` in its output. Repeat the same command to resume, or add other model/fold combinations in the same root. Keep partially scoped score directories as separate records.
- `evaluate` checks exact expected row and halo membership, equal-halo weighting, absence of duplicate views and valid positive densities. It writes per-projection, per-halo, per-fold, per-redshift and per-cross-section tables, paired intervals and radial and central profiles. A complete development run contributes 834 halos per method.
- `benchmark`, `padt-ablation`, `figures`, `report` and `package-paper` publish the paper-facing archive result. The report and figures are based on the exact verified publication receipts. Archive checkpoint replay is the separate `replay` command.

The historical holdout caveats, neural fit roles and statistical limits belong with any citation of the benchmark. [Technical reference](PAPER_TECHNICAL_REFERENCE.md)


## RF numerical-equivalence verification

The original workflow preserves exact decoded-array parity and its receipts under `rf/parity/`. The alternate `numerical-equivalence-v1` workflow requires explicit author approval bound to the five stored RF estimators, development dataset, and reference archive. It uses the historical numerical environment and the existing official evaluation code on development data only.

The numerical path verifies ordered projection and channel identities, positive finite densities, fit and reference hashes, the three approved prediction error bounds, and the five native metric differences for each fold and for the complete development cohort. The manifest recomputes the equal-halo aggregation from the aligned development score evidence and records that evidence in `model-manifest-numerical/rf-cohort-parity.json`. A numerical pass establishes the stated numerical equivalence. Exact-array parity remains a separate test. [Continuation commands and thresholds](FINAL_EXECUTION.md#resume-after-rf-recovery-job-5351625)

Kuma array `5352603` verified all 2,502 development projections from 834 halo groups. The largest fold maximum relative density error was `1.3166874304692484e-15`. The largest fold maximum and mean absolute log-density errors were `1.7763568394002505e-15` and `2.0250231594333923e-18` dex, respectively. The largest fold-level metric difference was `3.552713678800501e-15` percentage points for central density contrast MAE. All five pooled metric differences were zero at the recorded precision.
