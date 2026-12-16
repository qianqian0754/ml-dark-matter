# Final development and internal held-out execution

Use the [implementation ledger](IMPLEMENTATION_LEDGER.md) for verified work and pending dependencies. The standalone package requires the dependencies in [requirements.txt](../requirements.txt). The local scientific execution used macOS arm64, Python 3.12.11, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, Joblib 1.6.0, PyTorch 2.15.0 and Matplotlib 3.11.2. The historical Kuma module file loads GCC 13.2.0, Python 3.11.7, NumPy 1.26.4, SciPy 1.13.0 and scikit-learn 1.4.2 OpenMP, with the project environment’s cu121 PyTorch. Use that existing environment and the verified L40S resource configuration. The new SLURM jobs remain unsubmitted.

## Local reviewed development commands

From `darkmatter_final/`, with the verified original archive and prepared development cache:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
python -B run.py verify-data --cache results/prepared
python -B run.py analytical-investigation --cache results/prepared \
  --benchmark results/submission/benchmark --out results/analytical \
  --reference-script /path/to/fit_simple_function_mass.py
python -B run.py verify-development-scores --benchmark results/submission/benchmark \
  --development-cache results/prepared --investigation results/analytical \
  --out results/development-score-verification-full
python -B run.py export-heldout-members --development-cache results/prepared \
  --out results/heldout-members
python -B run.py inventory-heldout --cache results/prepared --bundle results/heldout-members \
  --investigation results/analytical --out results/heldout-readiness
python -B run.py publish-development --scores results/submission/benchmark \
  --ablation results/submission/padt_ablation --eda results/eda \
  --bundle results/heldout-members --investigation results/analytical \
  --verification results/development-score-verification-full --out paper_ready
```

The optional `--reference-script` runs only the hashed review file’s mass-independent fitting function. Omit it if the reviewer only needs to execute the adapted model. Use a separate output directory if changing that option on an existing run. The five-member prediction bundles and comparisons include independent integrity receipts. The official benchmarks and the candidate output are separate. [Data and archives](SOURCE_AND_ARTIFACTS.md) · [Numerical results](../paper_ready/analytical_investigation/RESULTS_ANALYSIS.md)

The additive model fits three independent signed radial functions to the halo-mean **linear** density difference and evaluates them at each native pixel radius, with a positive floor. The shared candidate has five parameters. It fits **log10 of the ratio of linear annular means** using equal weights over projections, channels and rings. It keeps the supplied bounds, nine starts, finite-difference optimizer, convergence rule, and q = 0. Its piecewise annular prediction retains within-ring CDM ratios and uses exact CDM identity outside the 50 px disk. Halo mass is available for frozen split verification and is excluded from the prediction function. The supplied script’s original main would use a different split, refit on all development data and score the holdout. The implemented run uses the frozen grouped folds and only calls its mass-independent optimizer as a numerical check.

## Transfer authorized input artifacts

Use a host alias already configured for Kuma. On the local machine from the repository root, provide the actual home paths. These commands ship the portable recorded weights and development evidence. The lab raw dataset should come from its existing authorized Kuma location. Keep all new writes under personal `/home`.

```bash
export KUMA_HOST=kuma2
export KUMA_PROJECT=/home/YOUR_KUMA_USER/cs433-final/darkmatter_final
export KUMA_RUN=/home/YOUR_KUMA_USER/cs433-internal-heldout

ssh "$KUMA_HOST" mkdir -p "$KUMA_PROJECT" "$KUMA_RUN/inputs"
rsync -a --exclude=results --exclude=paper_ready --exclude=paper_results --exclude=__pycache__ \
  darkmatter_final/ "$KUMA_HOST:$KUMA_PROJECT/"
rsync -a darkmatter_final/results/heldout-members/ "$KUMA_HOST:$KUMA_RUN/inputs/members/"
rsync -a darkmatter_final/results/submission/benchmark/ "$KUMA_HOST:$KUMA_RUN/inputs/benchmark/"
rsync -a darkmatter_final/results/submission/padt_ablation/ "$KUMA_HOST:$KUMA_RUN/inputs/ablation/"
rsync -a darkmatter_final/results/eda/ "$KUMA_HOST:$KUMA_RUN/inputs/eda/"
rsync -a darkmatter_final/results/analytical/ "$KUMA_HOST:$KUMA_RUN/inputs/analytical/"
rsync -a darkmatter_final/results/development-score-verification-full/ "$KUMA_HOST:$KUMA_RUN/inputs/verification/"
ssh "$KUMA_HOST"
```

The input transfer is approximately 646 MiB here, chiefly the lossless candidate forecasts needed for OOF validation before selection. The portable bundle contains 10 epoch-30 neural checkpoints, their statistics, five verified additive coefficient records and five RF reference fingerprints. It contains no original RF estimator payload. Request data and artifact access from the lab or team custodian. Reviewer authorization to personal cluster storage remains unverified. The existing [artifact index](PRETRAINED_ARTIFACTS.json) identifies the authorized source files.

## Kuma dependency order

On the Kuma login node, enter the paths used for transfer and the existing authorized raw file and environment script.

```bash
export DM_FINAL_PROJECT="$HOME/cs433-final/darkmatter_final"
export DM_FINAL_RUN="$HOME/cs433-internal-heldout"
export DM_STAGE_ENV="/path/to/existing/scripts/stage4_env.sh"
export DM_RAW="/path/to/authorized/bahamas_matched.pkl"
export DM_BUNDLE="$DM_FINAL_RUN/inputs/members"
cd "$DM_FINAL_PROJECT"
launch() { bash scripts/submit_final_execution.sh "$@"; }
```

**A. Verify environment and inputs.** This compute job checks free space and native CUDA BF16, prepares the development-only cache, verifies the development density stream, and verifies the supplied model bundle. The submission process checks GPFS quota on the login node. Wait for successful completion before author selection.

```bash
PRE=$(launch preflight)
squeue -j "$PRE"
sacct -j "$PRE" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

**B. Select the analytical method explicitly.** Run on Kuma after preflight. Choose `simple_function` to retain the additive method or `simple-function-logratio` to approve the new candidate. Both choices generate a new five-model artifact. The selection expires older model manifests. Once predictions have been frozen, selection is locked.

```bash
source "$DM_STAGE_ENV"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$DM_FINAL_RUN/logs/matplotlib"
export DM_ANALYTICAL="simple_function"
export DM_AUTHOR="Full name of approving author"
stage4_python -B run.py select-analytical --model "$DM_ANALYTICAL" --author "$DM_AUTHOR" \
  --cache "$DM_FINAL_RUN/prepared" --benchmark "$DM_FINAL_RUN/inputs/benchmark" \
  --investigation "$DM_FINAL_RUN/inputs/analytical" --bundle "$DM_BUNDLE" \
  --workspace "$DM_FINAL_RUN/author"
APPROVED_DIR=$(stage4_python -B -c 'import json, pathlib, sys; p=pathlib.Path(sys.argv[1]); print(p/"selections"/json.loads((p/"current.json").read_text())["directory"])' "$DM_FINAL_RUN/author")
stage4_python -B run.py publish-development --scores "$APPROVED_DIR" \
  --ablation "$DM_FINAL_RUN/inputs/ablation" --eda "$DM_FINAL_RUN/inputs/eda" \
  --bundle "$DM_BUNDLE" --investigation "$DM_FINAL_RUN/inputs/analytical" \
  --verification "$DM_FINAL_RUN/inputs/verification" --out "${APPROVED_DIR}-paper"
```

**C–F. Recover RF, verify parity, prepare the manifest, execute CDM-only inference and freeze predictions.** Submit these only after the respective author and formal execution approvals. The two RF arrays each run five independent fold jobs. A failed upstream task prevents dependent jobs from running.

```bash
RF=$(launch rf "$PRE")
PARITY=$(launch parity "$RF")
MANIFEST=$(launch manifest "$PARITY")
INFERENCE=$(launch inference "$MANIFEST")
FREEZE=$(launch freeze "$INFERENCE")
sacct -j "$PRE,$RF,$PARITY,$MANIFEST,$INFERENCE,$FREEZE" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

The RF job reuses the frozen 200-tree estimator configuration, four-fit-fold partition, fit-only preprocessing and sampling. Its parity rule compares canonical float64 decoded linear distributions exactly by SHA-256 on the archived out-of-fold row order. The archived checkpoint-free RF evidence establishes the forecast to match, and equivalence tests established exact feature and decoding math. No comparison with a new formal forest has been measured. Any mismatch exits nonzero and requires author review on development data. Preserve the failed parity receipt and inspect the module versions and fit configuration. The local synthetic parity test establishes only the mechanism.

`model-manifest/manifest.json` must say `ready` and bind to all verified inputs before the CDM-only extraction can proceed. The extractor uses exact 80,000-byte CDM channel reads and writes a dedicated artifact with CDM and alignment metadata. The inference command receives only that artifact and the verified model members. The five-member averages are accumulated in float64 after decoding. `frozen/completion.json` binds the cohort, method, immutable predictions and evaluation configuration. No target-read job is queued by this sequence.

**G. Authorize scoring separately after reviewing the frozen receipt.** On the login node after freeze completes, issue the explicit authorization for these exact frozen files and then submit scoring.

```bash
cat "$DM_FINAL_RUN/frozen/completion.json"
stage4_python -B run.py authorize-heldout-scoring \
  --frozen "$DM_FINAL_RUN/frozen" --out "$DM_FINAL_RUN/target-authorization" \
  --author "$DM_AUTHOR" --confirmation score-frozen-internal-holdout
SCORE=$(launch score "$FREEZE")
```

The scoring command checks the authorization and forecast hashes before reading the target bytes. It verifies the exact archived raw dataset SHA-256. It confirms that the scoring source’s CDM agrees with the frozen inputs. The output contains one ensemble score population of 208 snapshot halos and 624 projections and has subgroup results by redshift and cross-section. `per_fold.csv` belongs to development CV only.

**H–I. Generate and transfer paper assets.** After scoring, publish inside your Kuma run root. Transfer the lightweight paper results and receipts only. The second command runs on the Mac.

```bash
PAPER=$(launch publication "$SCORE")
sacct -j "$SCORE,$PAPER" --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

```bash
mkdir -p darkmatter_final/results/formal-heldout-publication
rsync -a "$KUMA_HOST:$KUMA_RUN/publication/" darkmatter_final/results/formal-heldout-publication/
```

## Resources and restart behavior

| Phase | Allocation or estimate | Required inputs and success output |
|---|---|---|
| A | 4 CPUs, one L40S, 20 GiB RAM, 45-minute cap | Raw dataset, split and bundle. Verified `prepared/` and environment check. |
| C | 4 CPUs, GPU reservation for historical academic QoS, 20 GiB RAM per fold, 4-hour cap, at most 2 concurrent | Official RF task and verified bundle. Five `rf/fits/foldN` directories with model, statistics and fit receipt. The fits use CPU. |
| D | Same account/allocation as C, 1-hour parity and manifest caps | Five exact `rf/parity/foldN` receipts and `model-manifest/manifest.json` with readiness `ready`. |
| E–F | 4 CPUs, one L40S and 20 GiB RAM, 2-hour inference and 45-minute freeze caps | Verified manifest and raw dataset, then `cdm-only/`, `predictions/` and `frozen/`. |
| G–H | 4 CPUs, standard academic allocation, 20 GiB RAM, 2-hour cap per phase | Frozen forecast, author approval and verified raw data, then `scored/` and `publication/`. |

These are requested caps and storage estimates, not measured runtimes for the new formal jobs. The 20 GiB personal quota allowance covers the five forest estimators, development cache, compressed forecasts and staging. Shared `/work` is read-only for this workflow. GPFS quota checks run on the login node, and filesystem free-space, CUDA and bundle checks run on the compute node.

Check `sacct` and `$DM_FINAL_RUN/logs` after any failure. Correct the specific input or resource issue and submit the failed phase using the latest successful dependency. Completed outputs are verified and reused. An interrupted RF fit restarts its incomplete fold. A parity failure stops the chain. To diagnose alternatives, retain the failed evidence and use a separate output directory. A complete frozen set cannot be silently replaced, and the scoring approval must match its exact receipt.

## Outstanding artifact retrieval

The local mirror has the original neural checkpoints for all five folds and histories for folds 1–4. Three legacy fold-0 history files are absent. Their authorized origin is the legacy fold-0 training tree named by the Final CV catalog, under `training/<model>/selected/history.json`. The pinned SHA-256 digests are listed below.

| Model | SHA-256 |
|---|---|
| U-Net | `53e15ff0dcfb33a7269534015a3dbe008b91b783e205afb2116affad36183ae6` |
| PADT-Net | `c4b474fa3f655b47e47d0c4bf2fa52fe3b1e44f8218c0794302c50d68b1bf877` |
| Radial Expert | `261795d7485cc44f036525d991999593492646e4c19d83dea87828d57f4bbee3` |

If the custodian grants access, set `KUMA_LEGACY_FOLD0` to the approved source root and `LOCAL_LEGACY_FOLD0` to its local mirror path. Run this on the Mac, then export the model bundle into a fresh output directory.

```bash
for model in matched-unet padt-radial radial-expert; do
  dest="$LOCAL_LEGACY_FOLD0/training/$model/selected"
  mkdir -p "$dest"
  rsync -a "$KUMA_HOST:$KUMA_LEGACY_FOLD0/training/$model/selected/history.json" "$dest/"
  shasum -a 256 "$dest/history.json"
done
```

These histories affect supplementary interpretation. The missing five fitted RF estimators and their exact parity evidence are the formal inference dependencies. Main figures use approximately 7 inches of full-page printable width. This is a stated layout assumption because this workspace has no current course template. The team owns the four-page course report, ethics discussion, AI disclosure, references, repository link, commit identification, and submission. Codex assisted with this implementation and verification. [EPFL CS-433](https://www.epfl.ch/labs/mlo/machine-learning-cs-433/)
