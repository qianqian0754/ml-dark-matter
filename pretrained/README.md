# Fitted model artifacts

| Artifact | Delivery |
|---|---|
| Identity | Parameter-free, implemented in the source |
| [Analytical coefficients](analytical-members/members.json) | Five original log-ratio coefficient records with immutable fold and source identities |
| [Neural members](neural-members/members.json) | Five U-Net and five PADT-Net checkpoints with fit statistics, histories and the complete original bundle receipt |
| [Random Forest](rf-members.json) | Five external estimators, each paired with its own fit statistics, or fresh models produced with the frozen RF configuration |

The analytical delivery is a coefficient-only export. Its manifest records the original member-receipt and prediction-archive hashes. The original analytical prediction archive is approximately 614 MB. The neural bundle contains the historical additive baseline as a receipt-bound artifact. The released Simple Function is the mass-independent log-ratio fit.

The recovered RF artifacts reside in the project authors' Kuma storage. The five estimators total approximately 3.45 GiB. Ask the project authors for an authorized copy of each `forest.joblib` and `statistics.json`. Reviewer permission to retrieve artifacts from Kuma has not been verified. Preserve the estimator and statistics files as pairs under `fold0/` through `fold4/` in the directory passed to `--rf`. Only load trusted Joblib estimators.

The original recovered RF fits did not meet bitwise equality against the aligned development forecasts. The authors approved the numerical-equivalence policy after confirming floating-point-scale differences. It requires maximum relative density and absolute log-density errors at most 10⁻¹², mean absolute log-density error at most 10⁻¹⁴ dex, and each primary metric difference at most 10⁻⁸ in its native unit on every fold and on the complete development cohort. The score arrays, per-projection discrepancies and original reports and receipts are included. [RF fold and cohort evidence](../results/provenance/rf/) · [Report and failure-check implementation](../cdm_sidm/experiments/rf_numerical.py)

Use `python run.py verify-release` to check the included bytes and evidence. See the [reproduction guide](../docs/REPRODUCIBILITY.md) for fold-specific inference and fresh RF training.
