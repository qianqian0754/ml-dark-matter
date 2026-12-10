# Stage 6 · Training-free CDM detail preservation

For the empirical annular extension and trainable model, see [the PADT-Net runbook](STAGE6_PADT.md).

Stage 6 reads the completed Stage 5 Original U-Net forecast on development fold 0. It changes only inference-time log-density detail. No models are fitted, and the code has no held-out evaluation path.

## Method and relation to Stage 4

For one linear CDM image `X` and its three frozen positive U-Net predictions `B`, set `x = log10(X)` and `p = log10(B)`. In each cross section, evaluate

```text
H_sigma(z) = z − GaussianSmooth(z, sigma)
prediction = 10 ** (p + alpha * (H_sigma(x) − H_sigma(p)))
```

The grid uses Gaussian widths 0.5, 1 and 2 pixels and alpha values 0, 0.25, 0.5, 0.75 and 1. All three alpha-zero settings return the original density array exactly, so the tables show that row once. Alpha 1 gives the smoothed U-Net log density plus CDM high-pass detail. All variants use the same Stage 5 forecast and no inference metadata. Filtering is spatial only with half-sample reflection and a radius of four sigma. The correction uses float64 with positive finite outputs and no new numerical floor or optimization.

Stage 4's `detail_controls` used this operation at sigma 2 with the same alpha grid. Stage 6 reuses that grid and the Stage 4 peak detector for visual crops. The Gaussian retains Stage 4's boundary rule and uses an integer radius for fractional sigma. Stage 4 calculated its high-pass fields in float32 and applied the benchmark positivity floor. This screen uses the exact positive reconstruction above and the current Stage 5 U-Net with fixed-epoch forecast provenance. Earlier Stage 4 results showed that stronger detail can harm paired fidelity even when an image looks sharper. [Stage 4 method and results](STAGE4.md)

## Provenance and selection

The loader checks the Stage 5 plan fingerprint, source and cohort hashes, the completed report's recorded fold forecast, the forecast container checksum and exact row order. It verifies epoch-80 U-Net checkpoint compatibility against the exact training rows, family, log-ratio transform configuration, and frozen schedule. The separate implementation smoke explicitly requires a completed Stage 5 smoke run and its shorter fixed-epoch checkpoint. Source forecasts are native positive linear projected density. The archive must be aligned to the original fold-0 rows and the fitted U-Net must have excluded every halo in that fold.

Seed 433 assigns whole fold-0 halos within redshift strata to calibration and assessment, alternating ranks after shuffle. The complete fold contains 83 calibration halos and 83 assessment halos with three projections each. Only calibration receives the full grid. The prespecified rule selects the smallest calibration TV response error among settings that beat U-Net on TV response error and do not increase radial change MAE or Log MAE. Ties prefer smaller alpha, then smaller sigma. If no setting qualifies, alpha 0 remains the choice. The calibration folder and its selection checksum are published before assessment scoring can begin. Assessment compares U-Net with the frozen choice once. It remains a development result from one original outer fold.

The same five Stage 5 metrics and equal-halo aggregation are used. Signed TV response is the original normalized TV response relative to CDM. Signed radial bias is the equal-annulus mean of `100 × (P_pred − P_true) / P_CDM` in percentage points. Negative values indicate underprediction. The exported profiles show the bias per annulus because the signed average can hide cancellation. The illustrative settings use the selected sigma, or sigma 2 on fallback, and show alpha 0, 0.25, 0.5 and 1 on a fixed median CDM-mass-proxy calibration halo. The Stage 4 CDM peak detector chooses the crop from projection zero. All columns share color scales by row, native orientation and nearest-pixel rendering.

## Results and verification

The formal Stage 5 fold-0 forecast and checkpoint lineage were validated on Kuma. Only the U-Net member was transferred. Its array checksum, exact row order and fold-0 native map bytes were verified against the original sources before the local evaluation. All five alpha-zero benchmark metrics matched the archived Stage 5 per-map values to within 10⁻¹² on all 1,494 fold-0 projection and cross-section pairs. The implementation also ran on the existing real-data Stage 5 smoke. All 77 repository tests passed, including exact alpha-zero identity, alpha-one reconstruction, positivity, halo separation and metric consistency. No real held-out maps or targets were read.

On calibration, all twelve nonzero settings lowered TV response error and radial change MAE, and all increased Log MAE. At sigma 2 and alpha 1, TV response error decreased from **52.11 to 9.50 pp**, radial change MAE from **7.64 to 7.26 pp**, and signed radial bias from **−5.86 to −4.43 pp**. Log MAE rose from **0.07470 to 0.08444 dex**, while delta correlation fell from **0.299 to 0.227**. The frozen choice was alpha 0, so the separate assessment contains only the original U-Net. Its signed radial bias was **−5.77 pp**. The calibration data show a trade-off between matching aggregate detail and reconstructing the target. TV alone cannot identify recovery of individual SIDM peaks.

The formal local sweep and plots took about **8–17 seconds** after source input verification and loading, and generated **9 MiB** of reports. The source check reads the pinned Stage 5 archive once and loads its U-Net member, approximately 114 MiB uncompressed, plus fold-0 reference maps as needed. Reserve 8 GiB of CPU memory and about 100 MiB for new result files. Runtime on Kuma will depend mainly on source storage, import time and figure rendering. No GPU computation is required.

[Fold-0 report](results/stage6_v1/fold0/assessment/index.html) · [Calibration CSV](results/stage6_v1/fold0/calibration/summary.csv) · [Assessment CSV](results/stage6_v1/fold0/assessment/summary.csv) · [Implementation smoke report](results/stage6_v1/smoke/assessment/index.html)

## Local smoke commands

From this project directory, use the existing completed Stage 5 smoke run and its cache. The example paths point to the local development smoke used for verification. If stored elsewhere, set `stage5_smoke` and its cache path to that run. The Python environment requires the existing project dependencies.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
stage6_smoke=$(mktemp -d /tmp/dm-stage6-smoke.XXXXXX)/run
export PYTHONPATH="/tmp/dm-stage5-cv-deps${PYTHONPATH:+:$PYTHONPATH}"
../.venv/bin/python -B -m unittest discover -s tests -p test_stage6.py -v
../.venv/bin/python -B -m dmbench.stage6 --smoke \
  --cache "$stage5_smoke/cache" --cv "$stage5_smoke/run" --out "$stage6_smoke"
open "$stage6_smoke/assessment/index.html"
```

## Kuma commands

Deploy a separate source tree from your Mac.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6'
rsync -rt --exclude __pycache__ dmbench configs scripts STAGE6.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6/
ssh kuma.hpc.epfl.ch
```

From the Kuma login node, check home quota and run the analysis in a compute allocation. The established academic L40S setup reserves a GPU. The benchmark itself runs on the CPU. All new outputs go to home. Historical experiment paths are read only.

```bash
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_CACHE="$DM_WORK/cache_all"
export DM_PYTHON="$DM_WORK/venv/bin/python"
export DM6_SOURCE=/home/qili/dm_screening_stage5_cv/cv_v1
export DM6_RUN=/home/qili/dm_screening_stage6/fold0_v1
/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size auto shome

srun --account=cs-433 --qos=academic --partition=l40s --gres=gpu:1 \
  --cpus-per-task=4 --mem=8G --time=00:15:00 --export=ALL bash -c '
    set -e
    cd "$DM_PROJECT"
    source scripts/stage4_env.sh
    stage4_python -B -m dmbench.stage6 --cache "$DM_CACHE" --cv "$DM6_SOURCE" --out "$DM6_RUN"
  '
```

The default `all` publishes calibration before assessment. Use `--phase calibrate` or `--phase assess` to run each phase separately. A retry verifies and reuses any completed phase. To sync results from the Mac:

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
mkdir -p results/stage6_v1/kuma_fold0
rsync -rt --exclude '*.lock' kuma.hpc.epfl.ch:/home/qili/dm_screening_stage6/fold0_v1/ \
  results/stage6_v1/kuma_fold0/
open results/stage6_v1/kuma_fold0/assessment/index.html
```
