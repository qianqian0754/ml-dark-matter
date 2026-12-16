# Final analytical approval and Kuma execution

The authors approved `simple-function-logratio`. The explicit selection and the regenerated [five-model development publication](../paper_ready_approved/REPORT_EVIDENCE_MAP.md) are complete. The original additive publication remains in [paper_ready](../paper_ready/REPORT_EVIDENCE_MAP.md). RF recovery job `5351625` completed all five folds. The original exact parity job `5351634` retains its failed receipts. The held-out target authorization is a distinct operator action after prediction freezing.

## Verified Kuma configuration

| Item | Verified path or setting |
|---|---|
| SSH login | `qili@kuma.hpc.epfl.ch`, tested on `kuma1.kuma.cluster` and `kuma2.kuma.cluster` |
| Source checkout on Mac | `/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2` |
| Deployment destination | `/home/qili/ml-project2/darkmatter_final`, new directory under the verified writable parent |
| Formal output root | `/home/qili/cs433-internal-heldout`, new directory under the verified writable home |
| Raw BAHAMAS pickle | `/work/cs-433/qili/data/bahamas_matched.pkl`, readable, 1,150,812,215 bytes |
| Development RF references | `/work/cs-433/qili/dm_screening/benchmark_v1`, the five frozen fold archives |
| Environment script | `/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_final_cv/scripts/stage4_env.sh` |
| Existing Python environment | `/work/cs-433/qili/dm_screening/venv/bin/python` |
| Slurm | Account `cs-433`, QOS `academic`, partition `l40s` |

The existing environment imported Python 3.11.7, NumPy 1.26.4, SciPy 1.13.0, scikit-learn 1.4.2, PyTorch 2.3.1+cu121, Joblib 1.6.0 and Matplotlib 3.11.2 on Kuma. The raw file was checked by path, readability and size. Preflight verifies the development density stream against the frozen source. The whole raw-file SHA-256 check belongs to authorized scoring because that check reads the target bytes.

The SCITAS report updated **2026-12-16 03:00** showed **23.85 of 100 GiB** used in personal home and **1,023.99 of 1,024 GiB** in the `cs-433` work fileset. `mmlsquota` could not read its GPFS configuration on either login node during verification. The submission script now uses the supported `sausage quotas --unit GiB` login-node report for the same 20 GiB run budget. The preflight still checks filesystem free space on the allocated worker. All new writes use home. [SCITAS quota documentation](https://scitas-doc.epfl.ch/faq/) · [Kuma resources](https://scitas-doc.epfl.ch/supercomputers/kuma/)

## Transfer the verified input artifacts

Run on the Mac. This copies the existing development evidence and the 15-history member bundle. It leaves the raw pickle and the original RF archives on Kuma. The transfer excludes local results and paper output from the code copy, then copies only the named inputs.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2"
export KUMA_HOST=qili@kuma.hpc.epfl.ch
export KUMA_PROJECT=/home/qili/ml-project2/darkmatter_final
export KUMA_RUN=/home/qili/cs433-internal-heldout
ssh "$KUMA_HOST" "mkdir -p '$KUMA_PROJECT' '$KUMA_RUN/inputs'"
rsync -a --exclude='/results/' --exclude='/paper_ready/' --exclude='/paper_ready_approved/' \
  --exclude='/paper_results/' --exclude='__pycache__/' --exclude='*.lock' \
  darkmatter_final/ "$KUMA_HOST:$KUMA_PROJECT/"
rsync -a darkmatter_final/results/heldout-members-final/ "$KUMA_HOST:$KUMA_RUN/inputs/members/"
rsync -a darkmatter_final/results/submission/benchmark/ "$KUMA_HOST:$KUMA_RUN/inputs/benchmark/"
rsync -a darkmatter_final/results/submission/padt_ablation/ "$KUMA_HOST:$KUMA_RUN/inputs/ablation/"
rsync -a darkmatter_final/results/eda/ "$KUMA_HOST:$KUMA_RUN/inputs/eda/"
rsync -a --exclude='*.lock' darkmatter_final/results/analytical/ "$KUMA_HOST:$KUMA_RUN/inputs/analytical/"
rsync -a darkmatter_final/results/development-score-verification-full/ "$KUMA_HOST:$KUMA_RUN/inputs/verification/"
ssh "$KUMA_HOST"
```

## Preflight and approval on Kuma

Run on the login node. This submits only preflight. It checks space on the compute filesystem, native CUDA BF16, the frozen split and development density stream, the transferred bundle, and all five pinned RF forecast arrays, including archive hashes and exact outer-row order.

```bash
export DM_FINAL_PROJECT=/home/qili/ml-project2/darkmatter_final
export DM_FINAL_RUN=/home/qili/cs433-internal-heldout
export DM_STAGE_ENV=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_final_cv/scripts/stage4_env.sh
export DM_RAW=/work/cs-433/qili/data/bahamas_matched.pkl
export DM_PYTHON=/work/cs-433/qili/dm_screening/venv/bin/python
export DM_BUNDLE=/home/qili/cs433-internal-heldout/inputs/members
export DM_RF_REFERENCE_ROOT=/work/cs-433/qili/dm_screening/benchmark_v1
export DM_ACCOUNT=cs-433 DM_QOS=academic DM_PARTITION=l40s
cd "$DM_FINAL_PROJECT"
launch() { bash "$DM_FINAL_PROJECT/scripts/submit_final_execution.sh" "$@"; }
sausage quotas --unit GiB
sausage --account cs-433 quotas --unit GiB
PRE=$(launch preflight)
printf 'Preflight job: %s\n' "$PRE"
sacct -j "$PRE" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

After preflight reports `COMPLETED` and `0:0`, reproduce the existing approval in the Kuma run workspace. The local receipt is preserved. Re-running selection on Kuma binds the receipt to its local artifact paths. This is the same approved model and source evidence. It publishes the approved development results without fitting another model.

```bash
source "$DM_STAGE_ENV"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$DM_FINAL_RUN/logs/matplotlib"
p() { stage4_python -B "$DM_FINAL_PROJECT/run.py" "$@"; }
p select-analytical --model simple-function-logratio --author 'Project authors' \
  --cache "$DM_FINAL_RUN/prepared" --benchmark "$DM_FINAL_RUN/inputs/benchmark" \
  --investigation "$DM_FINAL_RUN/inputs/analytical" --bundle "$DM_BUNDLE" \
  --workspace "$DM_FINAL_RUN/author"
APPROVED_DIR=$(stage4_python -B -c 'import json, pathlib, sys; p=pathlib.Path(sys.argv[1]); print(p/"selections"/json.loads((p/"current.json").read_text())["directory"])' "$DM_FINAL_RUN/author")
p publish-development --scores "$APPROVED_DIR" \
  --ablation "$DM_FINAL_RUN/inputs/ablation" --eda "$DM_FINAL_RUN/inputs/eda" \
  --bundle "$DM_BUNDLE" --investigation "$DM_FINAL_RUN/inputs/analytical" \
  --verification "$DM_FINAL_RUN/inputs/verification" --out "$DM_FINAL_RUN/approved-development-publication"
```

## Resume after RF recovery job 5351625

The original parity array `5351634` failed exact decoded-array equality. Its largest fold discrepancies were `1.4562299385433246e-15` relative density, `1.7763568394002505e-15` dex maximum absolute log-density, `1.7081627012542796e-18` dex mean absolute log-density and `5.508453954769383e-17` dex log-density RMSE. The original receipts stay in `rf/parity/`. The current continuation reuses every fitted checkpoint and the approved analytical selection.

The separately authorized `numerical-equivalence-v1` policy requires maximum relative density error at most `1e-12`, maximum absolute log-density error at most `1e-12` dex, and mean absolute log-density error at most `1e-14` dex. Each of the five official metrics must differ by at most `1e-8` in its native units in every fold and across the complete development cohort. Metric aggregation uses the original mean over three projections per snapshot halo and equal halo weights. The policy binds the existing RF fits, frozen row and channel identity, prepared development input, archived forecasts, and original scientific environment. The default CLI policy remains exact.

Deploy only the updated files from the Mac. This leaves the remote run directory and all completed artifacts in place.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/darkmatter_final"
rsync -avR ./experiments/rf_numerical.py ./experiments/final_cli.py ./experiments/heldout.py \
  ./scripts/submit_final_execution.sh ./scripts/slurm_final_execution.sh \
  qili@kuma.hpc.epfl.ch:/home/qili/ml-project2/darkmatter_final/
ssh qili@kuma.hpc.epfl.ch
```

On the login node, create the explicit author receipt and submit five numerical checks. Use the approved model artifacts already stored in the run directory. Slurm rejected a dependency on the already-completed recovery job `5351625`. The authorization verifies all five completed fits before the new parity array is submitted.

```bash
export DM_FINAL_PROJECT=/home/qili/ml-project2/darkmatter_final
export DM_FINAL_RUN=/home/qili/cs433-internal-heldout
export DM_STAGE_ENV=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_final_cv/scripts/stage4_env.sh
export DM_PYTHON=/work/cs-433/qili/dm_screening/venv/bin/python
export DM_RAW=/work/cs-433/qili/data/bahamas_matched.pkl
export DM_BUNDLE="$DM_FINAL_RUN/inputs/members"
export DM_RF_REFERENCE_ROOT=/work/cs-433/qili/dm_screening/benchmark_v1
export DM_RF_NUMERICAL_AUTHORIZATION="$DM_FINAL_RUN/rf-numerical-authorization"
export DM_ACCOUNT=cs-433 DM_QOS=academic DM_PARTITION=l40s
cd "$DM_FINAL_PROJECT"
source "$DM_STAGE_ENV"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$DM_FINAL_RUN/logs/matplotlib"
launch() { bash "$DM_FINAL_PROJECT/scripts/submit_final_execution.sh" "$@"; }
stage4_python -B run.py authorize-rf-numerical-parity --cache "$DM_FINAL_RUN/prepared" \
  --bundle "$DM_BUNDLE" --rf "$DM_FINAL_RUN/rf" --out "$DM_RF_NUMERICAL_AUTHORIZATION" \
  --author 'Project authors' --confirmation authorize-rf-numerical-equivalence \
  --justification 'RF recovery 5351625 completed. Exact parity 5351634 showed only floating-point-scale discrepancies. Authorize the stated numerical thresholds on development data with unchanged RF fits and benchmarks.'
PARITY=$(launch parity-numerical)
printf 'Numerical parity job: %s\n' "$PARITY"
sacct -X -n -P -j "$PARITY" --format=JobID,State,ExitCode
```

Wait for all five tasks to finish with `COMPLETED|0:0`. The five new receipts are in `rf/parity-numerical/foldN`. Each records the measured discrepancies and five official metric pairs for its fold. The manifest job verifies all five receipts and independently assembles the complete development cohort scores in `model-manifest-numerical/rf-cohort-parity.json`. An invalid receipt or out-of-threshold cohort result prevents manifest readiness.

```bash
MANIFEST=$(launch manifest "$PARITY")
INFERENCE=$(launch inference "$MANIFEST")
FREEZE=$(launch freeze "$INFERENCE")
printf 'MANIFEST=%s INFERENCE=%s FREEZE=%s\n' "$MANIFEST" "$INFERENCE" "$FREEZE"
sacct -X -n -P -j "$PARITY,$MANIFEST,$INFERENCE,$FREEZE" --format=JobID,State,ExitCode
```

These are new jobs. The cancelled jobs `5351635`, `5351636` and `5351637` remain historical. Stop at prediction freeze. This continuation does not authorize held-out SIDM access or scoring.

### Resume after the inference CLI correction

The first numerical manifest job `5352664` succeeded. Job `5352665` produced the verified CDM-only archive and then failed because the CLI passed the CDM path under the wrong argument name. Freeze job `5352666` was cancelled. The corrected CLI is included in the deployment command above. The changed source hash requires a new manifest, and the existing numerical parity and CDM receipts remain valid.

For this specific retry, use the login-node exports and `launch` function above. The parity array has already passed. Preserve the first manifest as a separate artifact before submitting the replacement chain. These commands were run once for the retry.

```bash
cd "$DM_FINAL_RUN"
test ! -e model-manifest-numerical.before-cli-fix-5352664 &&
test ! -e predictions && test ! -e frozen && test ! -e author/frozen.json &&
mv -T --no-clobber model-manifest-numerical model-manifest-numerical.before-cli-fix-5352664 &&
MANIFEST=$(launch manifest) &&
INFERENCE=$(launch inference "$MANIFEST") &&
FREEZE=$(launch freeze "$INFERENCE") &&
printf 'MANIFEST=%s INFERENCE=%s FREEZE=%s\n' "$MANIFEST" "$INFERENCE" "$FREEZE"
sacct -X -n -P -j 5352603,5352739,5352741,5352744 --format=JobID,State,ExitCode,Elapsed
```

The fresh manifest validates all five completed parity receipts and the pooled metric evidence. The inference job reuses `cdm-only/` after verifying its receipt. The freeze job verifies the prediction outputs and writes the immutable completion receipt under `frozen/`.

Kuma completed numerical parity array `5352603`, replacement manifest `5352739`, CDM-only inference `5352741` and prediction freeze `5352744`. The five-model forecasts cover all 624 held-out CDM projections. The SHA-256 of `/home/qili/cs433-internal-heldout/frozen/completion.json` is `b4052982bde10ec62b72940de1f8064e4ea80cd5de2b702e4413323e8c3c95c3`. The workflow stopped at this receipt. Held-out target access and scoring require separate authorization.

## RF recovery, exact parity, manifest, inference and freeze

Submit these phases when ready to start formal execution. The two arrays each have five tasks, one per fold. Slurm `afterok` dependencies stop the downstream chain if any RF fold fails exact parity.

```bash
RF=$(launch rf "$PRE")
PARITY=$(launch parity "$RF")
MANIFEST=$(launch manifest "$PARITY")
INFERENCE=$(launch inference "$MANIFEST")
FREEZE=$(launch freeze "$INFERENCE")
printf 'RF=%s PARITY=%s MANIFEST=%s INFERENCE=%s FREEZE=%s\n' \
  "$RF" "$PARITY" "$MANIFEST" "$INFERENCE" "$FREEZE"
sacct -j "$PRE,$RF,$PARITY,$MANIFEST,$INFERENCE,$FREEZE" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

The RF recovery uses the frozen 200-tree configuration and four fit folds. The parity acceptance rule is exact SHA-256 equality of the canonical float64 decoded arrays. The parity job verifies the pinned historical reference and then writes `rf/parity/foldN/parity.json` and `per_projection.csv` even when the refit differs. These report changed pixels and projections and absolute, relative, and log-density discrepancies. Preserve those receipts if a fold fails and review the actual differences before continuing.

```bash
for k in 0 1 2 3 4; do
  printf '\nFold %s\n' "$k"
  cat "$DM_FINAL_RUN/rf/parity/fold$k/parity.json" || true
done
```

A successful manifest must report `ready`. Inference uses a CDM-only artifact and averages five separately decoded members in float64. Before scoring, the frozen receipt binds the 624 verified rows, selected methods, prediction archive and metric configuration.

## Separate target authorization and final publication

Run only after `FREEZE` completes, after reviewing the receipt, and after obtaining explicit authorization for held-out SIDM target scoring. Enter the name of the person giving that authorization. The commands above do not run this stage.

```bash
sacct -j "$FREEZE" --format=JobID,State,ExitCode,Elapsed,MaxRSS
cat "$DM_FINAL_RUN/frozen/completion.json"
read -r -p 'Name of the author explicitly authorizing SIDM target scoring: ' SCORING_AUTHOR
p authorize-heldout-scoring --frozen "$DM_FINAL_RUN/frozen" \
  --out "$DM_FINAL_RUN/target-authorization" --author "$SCORING_AUTHOR" \
  --confirmation score-frozen-internal-holdout
SCORE=$(launch score "$FREEZE")
PAPER=$(launch publication "$SCORE")
printf 'SCORE=%s PAPER=%s\n' "$SCORE" "$PAPER"
sacct -j "$SCORE,$PAPER" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

Scoring verifies the exact authorization and prediction hashes before reading any SIDM targets. The output cohort contains 208 snapshot halos and 624 projections. It contains no held-out fold scores because the forecast is a five-member ensemble. When publication succeeds, transfer the final evidence to the Mac.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2"
mkdir -p darkmatter_final/results/formal-heldout-publication
rsync -a qili@kuma.hpc.epfl.ch:/home/qili/cs433-internal-heldout/publication/ \
  darkmatter_final/results/formal-heldout-publication/
```

## Reproduce the approved paper locally

From the repo root, run with the Python environment described in the [README](../README.md). The supplied comparison was generated using only the development cohort. These commands reuse the verified local inputs.

```bash
cd darkmatter_final
python -B run.py verify-data --cache results/prepared
python -B run.py select-analytical --model simple-function-logratio --author 'Project authors' \
  --cache results/prepared --benchmark results/submission/benchmark \
  --investigation results/analytical --bundle results/heldout-members-final --workspace results/final-author
APPROVED_DIR=$(python -B -c 'import json, pathlib; p=pathlib.Path("results/final-author"); print(p/"selections"/json.loads((p/"current.json").read_text())["directory"])')
python -B run.py publish-development --scores "$APPROVED_DIR" --ablation results/submission/padt_ablation \
  --eda results/eda --bundle results/heldout-members-final --investigation results/analytical \
  --verification results/development-score-verification-full --out paper_ready_approved
```

If reproducing the original comparison, the exact supplied reference script on this Mac is `/Users/liqian/Desktop/fit_simple_function_mass.py`. Its SHA-256 is pinned in the implementation. The optional reference check calls only its mass-independent fitting function. The execution path uses the frozen grouped folds and the CDM-only prediction contract.

## Resources, restart and access

Jobs request four CPUs, one L40S allocation and 20 GiB RAM. Preflight and freeze request 45 minutes. RF recovery requests four hours per fold and parity and manifest generation each request one hour. Inference, scoring and publication each request two hours. These are allocations and time caps. Actual new formal runtimes remain unmeasured. An incomplete RF fold restarts that fold. Completed outputs are reused only after integrity verification. Logs are in `/home/qili/cs433-internal-heldout/logs`.

All fifteen archived histories are now present in the final member bundle. The three previously absent histories were recovered from `/home/qili/stage6_padt_v2_1/fold0/training` and matched their original catalog digests. No model was fit to reconstruct a history. [Training summary](../paper_ready_approved/development/appendix/TRAINING_BEHAVIOR.md)

The final bundle, prepared development cache and candidate arrays are external to Git. A reviewer needs authorization for the raw pickle and checkpoint bundle to reproduce the entire workflow. The publication files are portable. [Data and artifact retrieval](SOURCE_AND_ARTIFACTS.md)
