# Reproducing the experiments

Run the commands from the repository root. Paths may be absolute or relative to the calling directory. Use a new output directory when changing inputs. Completion receipts bind generated files to their inputs and settings.

## Environment

The CPU quick start was verified with Python 3.12.11 and `requirements.txt` in a fresh virtual environment. Follow the [README quick start](../README.md#quick-start--workflow-a). An original serialized RF estimator requires the [recorded compatibility pins](../pretrained/README.md#original-random-forest-members). Formal neural fits use the environment recorded in [requirements-kuma.txt](../requirements-kuma.txt). The recorded scientific stack was Python 3.11.7, NumPy 1.26.4, SciPy 1.13.0, scikit-learn 1.4.2, Joblib 1.6.0 and PyTorch 2.3.1+cu121 on an NVIDIA L40S. The original environment probe also recorded Matplotlib 3.11.2 for publication. Use a compatible Linux host with a CUDA 12.1-capable NVIDIA driver and BF16 support for formal training. The CUDA requirement applies to formal neural fitting. Local CPU preparation, inference, statistical evaluation and publication use the general environment.

```bash
python3.11 -m venv work/env-cuda
source work/env-cuda/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-kuma.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.cuda.get_device_name())'
```

The requirements file supplies the CUDA 12.1 PyTorch extra index and the original recorded package versions. [Official PyTorch 2.3.1 wheel instructions](https://pytorch.org/get-started/previous-versions/#v231)

The experiment fixes seeds, cohorts, checkpoint policies and precision settings. Refits on a different software stack or hardware can yield different floating-point results. Use the shipped fit artifacts to reproduce established predictions. [RF tolerance policy](../pretrained/README.md)

## Full development from scratch

```bash
DATA=${DATA:-data/bahamas_matched.pkl}
python run.py prepare-data --data "$DATA" --out work/prepared
python run.py verify-data --cache work/prepared
python run.py eda --cache work/prepared --out work/eda
python run.py cross-validate --cache work/prepared --device cuda --out work/cv
python run.py evaluate --cache work/prepared --predictions work/cv/predictions --out work/cv-rescore
```

The benchmark trains all five approved methods and saves their fitted members under `work/cv/fits/MODEL/foldN/`. Forecasts and grouped outer-fold evaluation appear under `work/cv/predictions/` and `work/cv/scores/all/`. Use `fit` and `infer` for one fold.

```bash
python run.py fit --cache work/prepared --model simple-function-logratio --fold 0 --out work/simple-fit
python run.py infer --cache work/prepared --model simple-function-logratio --fold 0 \
  --fit-dir work/simple-fit --out work/simple-outer
python run.py cross-validate --cache work/prepared --model rf --device cpu --out work/rf-cv
```

The final RF command fits all five folds. The frozen configuration includes 200 trees per fold. Full RF training and estimator serialization require substantial memory, time and disk space.

### Architecture and loss ablations and publication

Run all six groups with the first command. Repeat `--group` to select specific groups for a smaller run, for example `--group architecture --group radial` in a separate output directory. The six frozen groups are `architecture`, `radial`, `tv`, `balance`, `additional` and `multi`. Predictions, paired intervals, effective loss coefficients and diagnostics are recorded in the ablation output. [Ablation design](../configs/padt_ablation.json)

```bash
python run.py padt-ablation --cache work/prepared --device cuda --out work/ablation
python run.py publish-development --scores work/cv/scores/all --cv work/cv \
  --eda work/eda --ablation work/ablation/comparison --out work/development-paper
```

Publication writes `work/development-paper/development/main/table2_component_ablation.csv` from matched benchmark, EDA, ablation, and training-history receipts. With those saved artifacts, running just the publication command regenerates the table. The archived component table and full variant scores are available for checking the report directly. [Component comparisons](../results/development/development/main/table2_component_ablation.csv) · [Full variant scores](../results/development/development/appendix/ablation_comparison_tables.csv)

The script below runs preparation, EDA, five-model grouped CV, all six ablation groups, full development publication and the historical analytical comparison. Results land in `work/full-development/development-paper/` and `work/full-development/analytical-investigation/`. The [frozen neural settings](../configs/neural.json) specify 30 epochs, batch size 16, AdamW, cosine learning-rate decay, rotation augmentation and checkpoint selection. Use the recorded configurations for exact settings.

```bash
bash scripts/reproduce_development.sh "$DATA" work/full-development
```

### Inference with supplied artifacts

```bash
python run.py infer --cache work/prepared --model matched-unet --fold 0 --pretrained \
  --limit 3 --out work/pretrained-unet
python run.py infer --cache work/prepared --model padt-radial --fold 0 --pretrained \
  --limit 3 --out work/pretrained-padt
```

The `--limit` examples exercise a subset. Remove it for a complete outer fold that can be evaluated. Use `--model simple-function-logratio` for the analytical member or `--model rf --rf /path/to/authorized-rf` for the recovered RF member. Use a different `--out` for each prediction directory. [RF files and artifact hashes](../pretrained/README.md)

## Pretrained benchmark

Supply the verified original dataset and cache, plus either the original RF files or the RF-only fits described above. All CPU workflows run without a scheduler, cluster login or research checkout.

```bash
DATA=${DATA:-data/bahamas_matched.pkl}
python scripts/download_data.py --verify-only --data "$DATA"
python run.py prepare-data --data "$DATA" --out work/prepared
python scripts/reproduce_pretrained.py --data "$DATA" --cache work/prepared --rf-dir "${RF_DIR:?Set RF_DIR}" --population both --device cpu --out work/benchmark
```

For RF-only refits use `--rf-fits work/rf-cv/fits` instead of `--rf-dir` and choose a separate output. For a complete fresh benchmark use `--fits work/full-development/cv/fits --cache work/full-development/prepared`. Omit `--cache` to have the driver prepare the data under its output root. The driver loads all five-fold fit members before predicting, evaluates 25 complete model-fold forecasts in `development/predictions/`, validates exact fold coverage, computes subgroups and paired intervals, and publishes benchmark figures and tables. `development/scores/` records the metrics and representative arrays. `development/paper/` contains the benchmark only. Full development publication separately consumes EDA, ablations and matching training artifacts.

At the internal held-out stage the driver stops at `heldout/frozen/` and prints commands for a new authorization, scoring and publication. Its dedicated `--population development` and `--population heldout` modes run either population. Formal and synthetic data use separate labels and receipts.

### Full-precision comparisons

```bash
python scripts/compare_results.py --reference results/development/development/main/table1_benchmark.csv --actual work/benchmark/development/paper/development/main/table1_benchmark.csv
python scripts/compare_results.py --reference results/heldout/heldout/main/table1_benchmark.csv --actual work/benchmark/heldout/paper/heldout/main/table1_benchmark.csv
```

The comparator reports relative differences against the magnitude of the reference, leaving a blank when the reference is zero. Each comparison checks all five models and metrics. Exit status is 2 for invalid inputs and 1 for failing an explicitly requested tolerance. With no supplied tolerances, a valid comparison reports differences and exits 0. With `--atol` or `--rtol`, each difference must meet `atol + rtol × |reference|` in the native metric unit. The historical RF member policy concerns alignment with archived development forecasts. [Original RF policy](../pretrained/README.md#original-rf-numerical-equivalence-policy)

## Internal held-out inference and scoring

Prepare the manifest using all five-fold fits from the development benchmark. For the original fitted cohort, replace `--fits work/cv/fits` with `--rf /path/to/authorized-rf` to combine recovered RF estimators with the shipped neural and analytical members. For RF-only refits replace it with `--rf-fits work/rf-cv/fits` to use the shipped non-RF members. The modes produce separately identified forecasts. The manifest binds every model input file and the fixed evaluation specification before any held-out CDM extraction.

```bash
python run.py prepare-heldout-manifest --cache work/prepared --fits work/cv/fits \
  --out work/heldout/manifest
python run.py verify-heldout-manifest --manifest work/heldout/manifest
python run.py extract-heldout-cdm --manifest work/heldout/manifest --raw "$DATA" \
  --authorization extract-cdm-only --out work/heldout/cdm
python run.py infer-heldout --manifest work/heldout/manifest --cdm work/heldout/cdm \
  --out work/heldout/predictions
python run.py freeze-heldout --manifest work/heldout/manifest --cdm work/heldout/cdm \
  --predictions work/heldout/predictions --out work/heldout/frozen
```

Inference reads the CDM-only artifact. Identity is evaluated once. The fitted methods average five decoded linear-density fields in float64. After reviewing the immutable freeze receipt, the authorized scorer records their identity and runs scoring. Set `SCORER` to the authorized scorer's name.

```bash
python run.py authorize-heldout-scoring --frozen work/heldout/frozen --author "${SCORER:?Set SCORER}" \
  --confirmation score-frozen-internal-holdout --out work/heldout/authorization
python run.py score-heldout --manifest work/heldout/manifest --cdm work/heldout/cdm \
  --predictions work/heldout/predictions --frozen work/heldout/frozen \
  --authorization work/heldout/authorization --raw "$DATA" \
  --out work/heldout/scores
python run.py publish-heldout --scores work/heldout/scores --out work/heldout/paper
```

The scorer verifies the freeze, approval and raw-file digest before reading target maps. For the synthetic fixture, pass `--split work/fixture/split.npz` to the held-out commands that accept it and `--synthetic` to `publish-heldout`. A five-fold synthetic fit is needed to exercise ensemble inference. [Methods and limitations](METHODS.md)


## Analytical baseline and figures

With a verified cache, replay the two analytical methods from the original coefficient records. The other four rows and halo-level scores come from the original comparison. The script saves the recomputed scores, paired intervals, comparison table and radial figure together with the source identities.

```bash
python scripts/reproduce_analytical.py --cache work/prepared --out work/analytical-replay
python scripts/reproduce_analytical.py --out work/analytical-rendered
```

The second command redraws the historical radial figure and reformats the six-model table from the saved numerical evidence without raw data. For a refit of both analytical methods and evaluation alongside newly fitted comparators:

```bash
python scripts/reproduce_analytical.py --cache work/full-development/prepared --refit \
  --benchmark-scores work/full-development/cv/scores/all --out work/analytical-refit
```

The signed additive fit and forecast originate in `darkmatter_final/models/simple_function.py` and `training/inference.py` in the historical archive. The shared log-ratio fit, grouped scoring and paired intervals use the current scientific routines. The original six-model assembly used `darkmatter_final/experiments/analytical.py`. The original runtime and optional cross-implementation coefficient equivalence records remain published provenance.

For figure and table generation from saved **generated scores**, including representative maps, use the commands below. Each writes a fresh publication, verifies its score receipt and records a figure inventory. The shipped paper CSVs contain the numerical physical diagnostics but omit the full representative-map arrays used for the spatial image panels.

```bash
python run.py publish-development-benchmark --scores work/benchmark/development/scores --out work/rendered-development
python run.py publish-heldout --scores work/benchmark/heldout/scores --out work/rendered-heldout
```

The output directories `work/rendered-development/development/main/` and `work/rendered-heldout/heldout/main/` each contain `table1_benchmark.csv`, `figure2_spatial_reconstruction.pdf`, and `figure3_physical_fidelity.pdf`. To check the report’s improvement percentages and intervals against the archived holdout, use the full-precision benchmark and the `overall` comparisons. [Held-out benchmark CSV](../results/heldout/heldout/main/table1_benchmark.csv) · [Paired comparisons CSV](../results/heldout/heldout/appendix/paired_comparisons.csv)

See the [evidence map](../results/README.md) for EDA, supplementary panels, objective and training diagnostics and the inputs to each regeneration path.
