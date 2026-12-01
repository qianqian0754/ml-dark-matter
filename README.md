# Predicting SIDM0.1 mass maps from CDM

This EPFL CS-433 Machine Learning project asks whether a surrogate can predict matched self-interacting dark matter (SIDM0.1) mass maps from cold dark matter (CDM) maps. Both simulation channels include baryons. The experiment will compare identity and Gaussian smoothing with direct and residual U-Nets. Success depends on improvement over the baselines and preservation of scientifically relevant structure and statistics.

## Current status

The [research overview](research/RESEARCH_OVERVIEW.md) consolidates the frozen Fold 1 benchmark, model diagnostics, and decisions pending review.

The dataset audit, fixed z = 0 split, preprocessing verification, classical baselines, and three-seed Fold 1 model comparison are complete. The audit report is at `outputs/eda/audit_report.md`. The frozen split in `outputs/splits/z0_manifest.json` assigns 849 eligible pairs from 283 halo groups and keeps all projections of each halo together. Development has five fixed folds. See the [Phase 4B findings](outputs/training/phase4b-fold1-20261126T125116Z/findings.md) and [project plan](PROJECT_PLAN.md).

## Dataset

The local file `data/bahamas_matched.pkl` contains a `(meta, data)` tuple. The repository ignores `data/` and `.venv/`. Use the trusted local project copy and keep it out of version control and external services. Loading the pickle materializes the array in memory, so allow extra RAM for Python and plotting beyond the array size.

| Property | Verified locally |
| --- | --- |
| Array shape and dtype | `(3594, 4, 100, 100)`, `float64` |
| Array memory | 1.071 GiB |
| Channels in order | CDM+baryons, SIDM0.1+baryons, SIDM0.3+baryons, SIDM1+baryons |
| CDM–SIDM0.1 pairs | 3,324 rows with both mask entries true. Both maps are finite in every selected row. |
| Missingness | All 672 map slots flagged absent by `meta["mask"]` are entirely NaN. |
| Projection grouping | The paired rows have 1,108 distinct `(redshift, match_id)` keys. Each key has exactly one row for each projection label 0, 1, and 2. |

The metadata includes `mask`, `match_id`, `redshift`, `projection`, `log10_M200`, and model-specific fields for identification, matching, and normalization. Exact `match_id` values in the paired rows occur within a single redshift. Halo lineage across snapshots remains unresolved, so the observed keys support grouping projections within a snapshot only. Map units, normalization, pixel scale, and the centering and alignment conventions require confirmation.

## Local setup and inspection

From the repository root, use the existing `.venv` if it has NumPy and Matplotlib. For a fresh local environment, run the following with Python 3. The script was verified with Python 3.12.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy matplotlib
```

```sh
MPLBACKEND=Agg .venv/bin/python src/inspect_data.py
```

The script writes to `outputs/first_pair.png`, replacing that generated file if it already exists. The plot uses a shared floor derived from positive pixels in the displayed pair and shows the difference between the plotted log values. This transform is for visualization only.

The [reference notebook](data_loading_example.ipynb) shows the original loading and visualization. To run it locally, select a kernel with NumPy and Matplotlib and point its `filename` variable to the trusted local dataset.

## Preprocessing

The default run uses Fold 1 for validation (135 pairs, 45 groups) and Folds 2–5 for training (543 pairs, 181 groups). The test partition remains held out (171 pairs, 57 groups). Use `--validation-fold 2` through `--validation-fold 5` to fit a separate transform for another development fold against the same manifest.

```sh
.venv/bin/python -B -m src.preprocessing
.venv/bin/python -B -m unittest discover -s tests -v
```

[The preprocessing module](src/preprocessing.py) reads channels by name and fits a single global mean and population standard deviation to training CDM log₁₀ pixels. Both channels use `T(v) = (log10(v) - mean) / std` on finite, positive stored values. The transform uses no epsilon, clipping, or per-image scaling. The direct target is `T(SIDM0.1)`. The residual target is `T(SIDM0.1) - T(CDM)`, and reconstruction adds back `T(CDM)` before applying the inverse `10 ** (mean + std * z)`.

The command writes fold-specific statistics and precision checks to `outputs/preprocessing/z0_fold1.json` for the default fold. It fits on training CDM only and checks precision and reconstruction on training pairs. The module computes the transform and inverse in float64 and emits float32 representations by default. These operations recover stored pixel values. Physical interpretation still depends on confirmation of units, simulation normalization, pixel scale, centering, and alignment.

## Classical baselines

After running preprocessing, run `.venv/bin/python -B -m src.baselines` to evaluate identity, Gaussian smoothing, and log-space affine regression on Fold 1. The [findings report](outputs/baselines/findings.md) summarizes the validation results. The held-out test partition remains reserved.

## Phase 4B training

The controlled comparison uses the frozen Fold 1 artifacts and a PyTorch environment. From the repository root, run the fixed matrix with `bash scripts/run_phase4b.sh mps` or select `cuda` on a GPU allocation with a preconfigured PyTorch environment. Set `PYTHON` to the environment's Python executable when it differs from `.venv/bin/python`. Each model and seed writes its own run directory. The launcher reuses the archived residual CNN seed-433 run. On a cluster, use the allocation and scheduling procedures verified for that environment.

To run an individual job on an allocated GPU and consolidate a complete suite directory:

```sh
python -B -m src.train --device cuda --model direct-unet --seed 433 --run-dir "$suite/direct-unet-s433"
python -B -m src.phase4b "$suite"
```

The accepted model names are `direct-unet`, `residual-unet`, and `residual-cnn`. See [the launcher](scripts/run_phase4b.sh) for the required seed matrix and directory names. The report uses saved checkpoints for local-only map panels and leaves the test partition reserved.

## Configured experiments on Kuma

The [E02 performance and fidelity batch](configs/E02-performance-fidelity.json) compares fixed-rate L1, cosine annealing, and central L1 weights of 0.01 and 0.05. All runs use the direct/default U-Net, CUDA, seed 433 and the full frozen z = 0 Fold 1 training and validation sets. The earlier [training-size configuration](configs/E02-z0-learning-curve.json) remains available.

### Local Mac

Run from the project root. The SSH name below is the existing Kuma login entry in the local SSH config. The first command lists the files without connecting. Reuse the same snapshot ID throughout, and choose a new ID for later code changes or a failed transfer.

```sh
bash scripts/sync_to_cluster.sh --dry-run kuma.hpc.epfl.ch e02-fidelity-v1
bash scripts/sync_to_cluster.sh kuma.hpc.epfl.ch e02-fidelity-v1
```

Sync creates a separate checksum-verified snapshot under `/home/qili/ml-project2/.snapshots/`. Each submitted task runs from that snapshot. The project dataset link, Git checkout and existing results stay in their original locations.

### Kuma terminal in VS Code Remote SSH

Run verification first. It submits one short Slurm job using E02-D's central weight of 0.05 and returns after completion. Check its output for the dataset fingerprint checks, Python, dependencies and CUDA runtime, actual CUDA computation and GPU, finite-gradient training, preprocessing/evaluation agreement, and checkpoint reload. It checks the historical E01-A seed-433 checkpoint if available in the original archive, or if given its absolute path as an argument. A checkout without that file still tests reloading the new smoke checkpoint.

```sh
cd /home/qili/ml-project2/.snapshots/e02-fidelity-v1
bash -l scripts/verify_cluster.sh
```

After verification passes, submit the four independent jobs. The second argument is the maximum number of concurrent one-GPU tasks. Use a lower value if needed for your allocation. The output ID defaults to the config ID. To retry a failed submission or preserve a previous batch, give a new output ID as the third argument.

```sh
bash -l scripts/submit_experiment.sh E02-performance-fidelity 4
JOB=$(cut -d';' -f1 /home/qili/ml-project2/outputs/experiments/E02-performance-fidelity/logs/slurm_job_id)
squeue -j "$JOB"
sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode
```

CUDA training and verification run in Slurm allocations. Per-task training logs are under the batch's `runs/<run-id>/execution.log`. Check the batch's `logs/` directory for scheduler output and early launcher failures.

### Retrieve and consolidate on the Mac

After all jobs reach a terminal state, retrieve the batch into a new local directory. Add `--dry-run` before the host to preview transfer. The default excludes checkpoints. Use `--checkpoints` to retrieve them explicitly. The optional third positional argument is a new local output ID for a second retrieval.

```sh
bash scripts/sync_results.sh kuma.hpc.epfl.ch E02-performance-fidelity
.venv/bin/python -B -m src.experiment_report consolidate outputs/experiments/E02-performance-fidelity
.venv/bin/python -B -m src.experiment_index
```

Open `outputs/experiments/E02-performance-fidelity/REPORT.md`. The batch also contains `results.csv`, the two figures requested in the configuration, and `metadata.json` with the batch settings and snapshot fingerprint. Each run stores `run.json` with its exact row selection, transform, metrics, halo records and checkpoint selection, plus `history.json` and its execution log. Checkpoints stay on the training machine by default. Rerun consolidation to regenerate the report from compact records. For a saved checkpoint validation replay on the original backend, use `python -B -m src.train --config <original-json> --run-id <run-id> --batch-dir <batch-dir> --report-only`.

Configured training fits preprocessing and mass quartiles on the selected training halos, supports all five frozen folds, and uses the shared evaluator and validation checkpoint rule. The report separates dataset, fold, backend and protocol fields in the results table. The training-dynamics figure compares unweighted whole-map log MAE on training and validation. Online training objectives are logged separately. The radial figure uses the selected checkpoint's mean annular profile and average absolute annular error, with radii in pixels. The historical commands still use their archived output format.

### Historical output archival plan

The historical archives repeat reference metrics and include derived figures and summaries. For example, Phase 4A baseline tables and Gaussian references are read by the legacy trainer and D01. The Phase 4B and E01 reports read per-run comparison, pair, group, radial and history records, and the experiment index reads run configuration and checkpoint metadata. Start any future migration with a checksummed archive and a compatibility inventory. Regenerate the legacy reports and both index tables from a staged copy, and compare results and links before requesting approval to move anything. Run-level configurations, histories, checkpoint hashes, and scientifically distinct pair/halo diagnostics should be retained. Historical evidence remains in place.
