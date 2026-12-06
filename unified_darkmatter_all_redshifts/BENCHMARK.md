# Five-fold CDM to SIDM benchmark

Open [the research summary](results/research_summary.html) for the measured results and four proposed follow-ups. The current local report combines five-fold classical baselines with fold-0 neural diagnostics from a verified Kuma checkpoint. The complete neural and Random Forest comparison awaits the five-fold jobs. All scores in this workflow use development halos.

## Evidence and scope

- The source checksum and prepared cohort match Kuma. The all-redshift cache has 2,502 development projections from 834 snapshot halos and holds all three projections of each halo in one fold. The 624 held-out projections stay outside every fit, diagnostic, oracle and ensemble in this workflow. The source supplies no verified cross-redshift lineage or calibrated physical pixel scale. Map units are native projected total mass including baryons. The assumed center is the array midpoint.
- Gaussian smoothing leads the completed five-fold classical subset in log10 MAE at 0.08416 dex. Identity has the lowest radial error in this subset at 6.911 pp. Among the verified fold-0 neural runs, conditioning has the lowest log10 MAE at 0.075308 dex. Radial-loss U-Net has the lowest radial error at 7.397 pp. The reference improved by 0.000080 dex between the epoch-25 and epoch-80 budgets. The radial candidate’s best checkpoint stayed at epoch 25. These are different evaluation scopes.
- Fold-0 reference errors are largest in the outer area by total contribution. The 30–50 px band accounts for 50.4% of total pixel log error and covers 50.3% of pixels. High local CDM variation and high gradients have more error per pixel. The model predicts only 9.3% of the observed relative-correction variance at native resolution, and 9.5% after 8-pixel smoothing. Residual FFT energy is about 45% low, 37% intermediate and 18% high frequency. Both large-scale correction amplitude and fine structure deserve attention.
- On the reference replay, true non-radial log corrections move log10 MAE from 0.07544 to 0.03437 dex. Replacing just the coarse Gaussian component moves it to 0.05859 dex. Full linear annular matching takes radial error to numerical zero and raises pixel log10 MAE to 0.07964 dex. A 25% blend gives 0.07511 dex and 5.76 pp. These target-informed sensitivities support a multiscale correction model and a conservative radial blend.
- Held-block registration of the reference prediction lowers log error by about 0.0028 dex for translation, 0.0039 for affine, and 0.0038 for the regularized local model on the sampled cases. Wrong-halo maps can also gain substantially from fitting. The registration evidence gives weak support for prioritizing a deformation model. The fitted offsets describe images.
- The fixed CDM-only three-view ridge probe gains about 0.018 pp in core-change MAE across its three targets. The pairwise log-correction correlations across cross-sections are 0.57–0.58. The catalog’s direct redshift and CDM log-mass features merit a five-fold check. Extra views define a separate input setting.
- Four-rotation TTA improves fold-0 reference log10 MAE by about 0.000204 dex. CPU inference takes about 5 s standard and 20–21 s with TTA on the same 498 rows. Arithmetic and geometric averaging are close. The paired interval in the report is conditional on the one fitted model. Confirm the trade-off across folds before selecting a rule.

## Run on Kuma

The existing checkout, dataset, virtual environment, cache and fold-0 run were verified from the Kuma login node. Use a separate code directory for the benchmark to preserve the screening checkout. From this project directory on the Mac, run:

```bash
ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_benchmark_v1'
rsync -rt --exclude='__pycache__/' --exclude='*.npz' \
  dmbench configs scripts protocol run.py requirements.txt BENCHMARK.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_benchmark_v1/
ssh kuma.hpc.epfl.ch
```

Then run on Kuma:

```bash
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_benchmark_v1
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_DATA=/work/cs-433/qili/data/bahamas_matched.pkl
export DM_PYTHON="$DM_WORK/venv/bin/python"
export DM_CACHE="$DM_WORK/cache_all"
export DM_RUN="$DM_WORK/benchmark_v1"

cd "$DM_PROJECT"
"$DM_PYTHON" -c 'from importlib.metadata import version; print(version("torch"))'
"$DM_PYTHON" -B run.py verify-cache --cache "$DM_CACHE"
"$DM_PYTHON" -B run.py benchmark-plan --cache "$DM_CACHE" --out "$DM_RUN" \
  --reuse-screen "$DM_WORK/improvement_v1"
cat "$DM_RUN/matrix.csv"
bash scripts/submit_benchmark.sh
```

If the verified cache is missing in a new workspace, prepare it with `"$DM_PYTHON" -B run.py prepare --data "$DM_DATA" --cache "$DM_CACHE" --redshift all` and keep the same seed. The existing environment reported PyTorch 2.3.1+cu121. The plan uses its observed automatic BF16 setting with GPU tensor caching.

The default matrix contains 30 jobs across one seed and five folds. Five classical jobs produce Identity, fixed log-Gaussian smoothing, log-affine and the existing radial function. Five fit RF. The other 20 cover CNN and three U-Net variants. Fold-0 reference, radial and conditioning reuse checks exact training source hashes, configuration, rows, full budget and checkpoint identity. Reused jobs replay inference, including TTA. Core weighting remains in the verified screening table.

Kuma’s academic QoS rejected a CPU-only reservation with `QOSMinGRES`. The default launcher therefore uses one shared array with a maximum of four active one-GPU reservations. Classical, RF and aggregation use CPU computation. If you have access to a CPU-capable partition and QoS, set `DM_CPU_MODE=cpu`, `DM_CPU_PARTITION`, and the appropriate `DM_ACCOUNT` and `DM_QOS` before submission. The launcher will split CPU and GPU arrays and keep GPU concurrency at four.

```bash
squeue --me
sacct -X --user="$USER" --name=dm-benchmark,dm-aggregate --format=JobID,State,Elapsed,MaxRSS,ExitCode
ls "$DM_RUN/logs"

# After the previous array and aggregation job finish, retry missing work.
"$DM_PYTHON" -B run.py benchmark-pending --cache "$DM_CACHE" --out "$DM_RUN" --lane cpu
"$DM_PYTHON" -B run.py benchmark-pending --cache "$DM_CACHE" --out "$DM_RUN" --lane cuda
bash scripts/submit_benchmark.sh

# From a CPU-capable allocation, manually retry aggregation if needed.
bash scripts/slurm_benchmark.sh aggregate

# Add the verified preliminary table alongside the five-fold results.
"$DM_PYTHON" -B run.py research-report --results "$DM_RUN/results" --screen "$DM_WORK/improvement_v1"
```

When retrying a neural job, retain the original run path, code, fold, seed and precision. The latest checkpoint restores training state. Completed compatible tasks skip automatically. Submission schedules aggregation after a successful array. A failed task leaves a pending job ID and its own Slurm log. The report is published as a complete directory after aggregation succeeds.

## Results and synchronization

```text
results/
  stage_01_baselines/     OOF metrics, per-halo scores, paired contrasts, fold spread and costs
  stage_02_diagnostics/   Representative panels, decomposition, localization, spectra and registration
  stage_03_oracles/       Target-informed validation sensitivities and paired comparisons
  stage_04_inference/     TTA, inference costs and cross-fitted ensembles
  decision_evidence.csv
  benchmark_provenance.json
  research_summary.html
```

Back on the Mac, run from the project directory:

```bash
bash scripts/sync_results.sh kuma.hpc.epfl.ch /work/cs-433/qili/dm_screening/benchmark_v1/results
open results/research_summary.html
```

Synchronization stages the lightweight files, keeps the previous local snapshot, and uses the configured SSH alias. Predictions, training checkpoints and the map cache stay in their cluster directories. Set the optional third argument to publish into a different local directory.

## Methods and verification

- Annular log means and angular residuals are computed on the inscribed disk. Annular transforms leave corners unchanged. Linear SIDM mass annuli use native densities. Gaussian bands telescope from the 8 px smooth correction through adjacent 4/2/1 px differences to the unsmoothed residual. FFT residual energy uses full unitary coefficients with bands below 0.06, 0.06–0.18, and above 0.18 cycles/pixel, including DC in the coarse band. Windowed power and normalized real cross-power remain separate outputs.
- Localization reports per-bin log MAE, MAPE, pixel counts, area and error contribution, including redshift and mass strata. Registration fits bounded image-plane transforms on one set of spatial blocks and scores untouched target blocks. It includes a nearest-mass wrong-halo control. Target-informed outputs stay in the diagnostic stages.
- Inference weights are fit on the four other out-of-fold prediction sets for each assessed fold. The base models share development training data across CV fits. A strict nested estimate would require independent inner folds. Paired bootstrap intervals resample snapshot halos conditional on the fitted models. Fold SD is descriptive and there is one seed.
- Local verification used 27 unit/integration tests, a synthetic five-fold run including RF and neural models, the full real-data classical OOF subset, and fold-0 reference replay with oracles and TTA. The new five-fold jobs and new CUDA training paths await an authorized cluster launch.

Changed files are `dmbench/cli.py`, `dmbench/diagnostics.py`, `dmbench/neural.py` and the repository `.gitignore`. Added files are `dmbench/benchmark.py`, `dmbench/forensics.py`, `dmbench/inference.py`, `dmbench/morphology.py`, `dmbench/research_report.py`, `configs/benchmark_v1.json`, `scripts/slurm_benchmark.sh`, `scripts/submit_benchmark.sh`, `scripts/sync_results.sh`, `tests/test_benchmark.py` and this runbook.
