# CDM-to-SIDM density transformation

Predict three matched SIDM density maps from one 100 × 100 CDM projection. The output channels correspond to 0.1, 0.3 and 1.0 cm²/g and contain positive linear densities. The frozen dataset contains 1,042 snapshot halos and 3,126 projections. The benchmark uses five development folds with 834 halos and 2,502 projections. [Data access and split protocol](docs/DATA.md)

| Model ID | Method | Role |
|---|---|---|
| `identity` | Identity | Parameter-free null baseline |
| `simple-function-logratio` | Simple Function (log-ratio) | Approved analytical annular correction |
| `rf` | Random Forest | Pixel regression using image-derived features |
| `matched-unet` | U-Net | 118,163 parameters |
| `padt-radial` | PADT-Net | 145,617 parameters with a radial expert, spatial backbone and adaptive detail |

The U-Net uses standardized log CDM and radius. RF also uses Gaussian means, local standard deviation, gradient magnitude and map-wide mean. PADT-Net adds annular CDM features, a fit-only empirical radial prior, Gaussian scale decomposition and hard annular normalization. The five development metrics are Log MAE, LF-MAE, HF-MAE, Radial Change MAE and Central Density Contrast MAE. Scores give equal weight to snapshot halos. [Methods and reported trade-offs](docs/PAPER_TECHNICAL_REFERENCE.md)

## Installation and quick start

Use Python 3.11+ with a wheel-supported platform. The tested runtime was Python 3.12.11 on Apple Silicon. The dependency ranges are in [requirements.txt](requirements.txt), with tested versions and CUDA requirements in [Reproducibility](docs/REPRODUCIBILITY.md).

From the repository root, place the authorized raw file at `data/bahamas_matched.pkl`. Obtain it from the project data provider using [the data instructions](docs/DATA.md).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r darkmatter_final/requirements.txt
cd darkmatter_final
python run.py --help
python run.py inspect
python run.py prepare-data --data ../data/bahamas_matched.pkl \
  --split-manifest data/frozen_split.npz --out results/prepared
python run.py verify-data --cache results/prepared
python run.py eda --cache results/prepared --out results/eda
```

Preparation and EDA ran on the real development cohort. For an end-to-end CPU example using the real prepared data, the following fits the analytical baseline and scores outer fold 0.

```bash
python run.py fit --cache results/prepared --model simple_function --fold 0 \
  --device cpu --out results/example/fits/simple_function/fold0
python run.py infer --cache results/prepared --model simple_function --fold 0 \
  --fit-dir results/example/fits/simple_function/fold0 \
  --out results/example/predictions/simple_function/fold0
python run.py evaluate --cache results/prepared --model simple_function --fold 0 \
  --predictions results/example/predictions --out results/example/scores
```

The standalone training, inference and scoring commands require the prepared development data and their own fitted artifacts. The example is a single-fold run. Isolated synthetic tests exercised the complete fit-to-inference paths for all five models.

## Formal development reproduction

Run these commands from `darkmatter_final/` after preparation. Formal neural fitting requires a CUDA GPU with native BF16 support. CPU fits and replay can use `--device cpu` where shown. The formal commands implement the frozen budgets and were verified through reduced synthetic smoke runs and comparison against completed archive results.

```bash
python run.py fit --cache results/prepared --model matched-unet --fold 0 --device cuda \
  --out results/fits/matched-unet/fold0
python run.py infer --cache results/prepared --model matched-unet --fold 0 --device cuda \
  --fit-dir results/fits/matched-unet/fold0 --out results/predictions/matched-unet/fold0
python run.py cross-validate --cache results/prepared --config configs/benchmark.json \
  --device cuda --out results/development
python run.py evaluate --cache results/prepared --predictions results/development/predictions \
  --out results/development/scored
```

Use the same fit and inference commands with `identity`, `simple_function`, `rf` or `padt-radial`. Repeat `--model` and `--fold` on cross-validation or evaluation to select a subset. Reuse the same cross-validation output root to resume. Completed fits and predictions are checksum-verified and reused. Neural fitting resumes from an epoch-bound optimizer checkpoint. [Outputs, protocol and verification](docs/REPRODUCIBILITY.md)

`fit-ablation` accepts each approved architecture or loss investigation from [padt_ablation.json](configs/padt_ablation.json), with exact training weights in [neural.json](configs/neural.json). For a future run:

```bash
python run.py fit-ablation --cache results/prepared --model padt-fixed --fold 0 \
  --device cuda --out results/investigation/padt-fixed/fold0
```

## Final scientific execution

The [analytical investigation](paper_ready/analytical_investigation/RESULTS_ANALYSIS.md) evaluates the mass-independent annular log-ratio model on all five real development folds. The [approved paper-ready package](paper_ready_approved/REPORT_EVIDENCE_MAP.md) uses `simple-function-logratio` and includes the separate six-model evidence. The additive baseline and its historical results are preserved in the [original publication](paper_ready/REPORT_EVIDENCE_MAP.md). The [execution handover](docs/FINAL_EXECUTION.md) gives the explicit selection command and the frozen held-out workflow. The archive commands reproduce the historical registry. The selection command promotes the approved model into a separate final benchmark and manifest. The [implementation ledger](docs/IMPLEMENTATION_LEDGER.md) records execution evidence and pending formal work.

## Replay the archived publication

The existing five-fold scores, archived weights and hash-verified source replay use the optional read-only research checkout and verified archive. The archive commands take their options after the subcommand. [Artifact retrieval, sizes, checksums and source mapping](docs/SOURCE_AND_ARTIFACTS.md)

```bash
bash scripts/reproduce_development.sh
python run.py replay --model matched-unet --fold 0 --limit 3
python run.py replay --model padt-radial --fold 0 --limit 3
python run.py package-paper --results results/reproduced --out results/reproduced-paper
```

The script runs `benchmark`, `padt-ablation`, `figures` and `report` into `results/reproduced`. The original [full local HTML report](results/submission/report/index.html) remains available. It accepts `DM_ARCHIVE_ROOT` and `DM_REFERENCE` for authorized mirror and reference directories. The 3.1 MB paper assets include the [full-precision benchmark](paper_results/benchmark.csv), [LaTeX table](paper_results/benchmark.tex), [architecture ablation](paper_results/architecture_ablation.csv), [loss ablation](paper_results/loss_ablation.csv), [figures](paper_results/FIGURE_INVENTORY.md) and [findings](paper_results/RESULTS_ANALYSIS.md). These are development out-of-fold results.

## Layout and validation

| Directory | Purpose |
|---|---|
| `data/`, `models/`, `training/` | Frozen split, raw preparation, feature transforms, fitting and strict checkpoint inference |
| `evaluation/`, `experiments/` | Five scoring functions, halo aggregation, bootstrap, cross-validation and approved investigations |
| `analysis/`, `artifacts/` | Development EDA, publication, integrity checks and optional historical replay |
| `configs/`, `scripts/`, `tests/` | Frozen settings, archive reproduction entry point and verification |
| `docs/`, `paper_results/`, `results/` | Technical documentation, lightweight paper assets and local generated outputs |

From the repository root:

```bash
python -B -m unittest discover -s darkmatter_final/tests -p test_standalone.py -v
python -B -m unittest discover -s darkmatter_final/tests -p test_equivalence.py -v
```

The standalone suite copies the package into a temporary directory and runs the data-to-benchmark path there. The equivalence suite needs the authorized archive. The source project, datasets and libraries are credited in [the technical reference](docs/PAPER_TECHNICAL_REFERENCE.md). Its limitations include historical exposure of the internal holdout, different fit cohort sizes, unknown cross-snapshot lineage and the observed radial-versus-spatial trade-off.
