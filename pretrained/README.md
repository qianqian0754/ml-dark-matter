# Fitted model artifacts

| Artifact | Delivery |
|---|---|
| Identity | Parameter-free, implemented in the source |
| [Analytical coefficients](analytical-members/members.json) | Five original log-ratio coefficient records with immutable fold and source identities |
| [Neural members](neural-members/members.json) | Five U-Net and five PADT-Net checkpoints with fit statistics, histories and the complete original bundle receipt |
| [Random Forest](rf-members.json) | Five external estimators, each paired with its own fit statistics, or fresh models produced with the frozen RF configuration |

The analytical delivery is a coefficient-only export. Its manifest records the original member-receipt and prediction-archive hashes. The original analytical prediction archive is approximately 614 MB. The neural bundle contains the historical additive baseline as a receipt-bound artifact. The released Simple Function is the mass-independent log-ratio fit.

## Original Random Forest members

The five estimators total approximately 3.45 GiB. The historical storage location was `/home/qili/cs433-internal-heldout/rf/fits/`. Obtain the original paired files from an authorized custodian. Reviewer access and a shared download source have not been established. Supply a local directory containing `fold0/` through `fold4/`, with `forest.joblib` and `statistics.json` directly inside each fold. The loader checks both files against the original receipt and the [RF delivery manifest](rf-members.json). Joblib deserializes executable objects, so use the verified originals from a trusted custodian.

The recorded loading environment used Python 3.11.7, NumPy 1.26.4, SciPy 1.13.0, scikit-learn 1.4.2 and Joblib 1.6.0. The general environment may select a different scikit-learn version. To use the original estimators on a compatible CPU host:

```bash
python3.11 -m venv work/env-rf
source work/env-rf/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt numpy==1.26.4 scipy==1.13.0 scikit-learn==1.4.2 joblib==1.6.0
python -m pip check
python run.py infer --cache work/prepared --model rf --fold 0 --pretrained --rf "${RF_DIR:?Set RF_DIR}" --out work/original-rf-fold0
```

The final command requires the verified development cache and one original pair. It writes the fold's `predictions.npz` and `completion.json`. For the complete benchmark pass `--rf-dir "$RF_DIR"` to the [pretrained driver](../docs/REPRODUCIBILITY.md#pretrained-benchmark). Keep the CPU environment on the same packages when continuing to held-out inference.

## RF-only refits

```bash
python run.py cross-validate --cache work/prepared --model rf --device cpu --out work/rf-cv
```

All five refits are created under `work/rf-cv/fits/rf/foldN/`, with verified fold forecasts and an RF-only score table. Pass `--rf-fits work/rf-cv/fits` to the pretrained driver or to `prepare-heldout-manifest` to combine them with the shipped analytical and neural members. These refits are separate from the original serialized estimators. Use the environment that fitted them for inference.

## Original RF numerical-equivalence policy

The original recovered RF fits did not meet bitwise equality against the aligned development forecasts. The authors approved the numerical-equivalence policy after confirming floating-point-scale differences. It requires maximum relative density and absolute log-density errors at most 10⁻¹², mean absolute log-density error at most 10⁻¹⁴ dex, and each primary metric difference at most 10⁻⁸ in its native unit on every fold and on the complete development cohort. The score arrays, per-projection discrepancies and original reports and receipts are included. [RF fold and cohort evidence](../results/provenance/rf/) · [Report and failure-check implementation](../cdm_sidm/experiments/rf_numerical.py)

Use `python run.py verify-release` to check the included bytes and evidence. See the [reproduction guide](../docs/REPRODUCIBILITY.md) for fold-specific inference and fresh RF training.
