# Reproducing the experiments

Run the commands from the repository root. Paths may be absolute or relative to the calling directory. Use a new output directory when changing inputs. Completion receipts bind generated files to their inputs and settings.

## Environment

Install `requirements.txt` in a virtual environment for CPU prediction, synthetic training, and inspecting results. Formal neural fits use the environment recorded in [requirements-kuma.txt](../requirements-kuma.txt). The recorded scientific stack was Python 3.11.7, NumPy 1.26.4, SciPy 1.13.0, scikit-learn 1.4.2, Joblib 1.6.0 and PyTorch 2.3.1+cu121 on an NVIDIA L40S. The original environment probe also recorded Matplotlib 3.11.2 for publication. Install on a host with CUDA 12.1 and native BF16 support for formal training.

```bash
python -m pip install -r requirements-kuma.txt
```

The experiment fixes seeds, cohorts, checkpoint policies and precision settings. Refits on a different software stack or hardware can yield different floating-point results. Use the shipped fit artifacts to reproduce established predictions. [RF tolerance policy](../pretrained/README.md)

## Development

```bash
python run.py prepare-data --data data/bahamas_matched.pkl --out work/prepared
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

The script below runs preparation through development publication with the same settings.

```bash
bash scripts/reproduce_development.sh data/bahamas_matched.pkl work
```

### Inference with supplied artifacts

```bash
python run.py infer --cache work/prepared --model matched-unet --fold 0 --pretrained \
  --limit 3 --out work/pretrained-unet
python run.py infer --cache work/prepared --model padt-radial --fold 0 --pretrained \
  --limit 3 --out work/pretrained-padt
```

The `--limit` examples exercise a subset. Remove it for a complete outer fold that can be evaluated. Use `--model simple-function-logratio` for the analytical member or `--model rf --rf /path/to/authorized-rf` for the recovered RF member. Use a different `--out` for each prediction directory. [RF files and artifact hashes](../pretrained/README.md)

## Internal held-out inference and scoring

Prepare the manifest using all five-fold fits from the development benchmark. For the original fitted cohort, replace `--fits work/cv/fits` with `--rf /path/to/authorized-rf` to combine recovered RF estimators with the shipped neural and analytical members. The two modes produce separately identified forecasts. The manifest binds every model input file and the fixed evaluation specification before any held-out CDM extraction.

```bash
python run.py prepare-heldout-manifest --cache work/prepared --fits work/cv/fits \
  --out work/heldout/manifest
python run.py verify-heldout-manifest --manifest work/heldout/manifest
python run.py extract-heldout-cdm --manifest work/heldout/manifest --raw data/bahamas_matched.pkl \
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
  --authorization work/heldout/authorization --raw data/bahamas_matched.pkl \
  --out work/heldout/scores
python run.py publish-heldout --scores work/heldout/scores --out work/heldout/paper
```

The scorer verifies the freeze, approval and raw-file digest before reading target maps. For the synthetic fixture, pass `--split work/fixture/split.npz` to the held-out commands that accept it and `--synthetic` to `publish-heldout`. A five-fold synthetic fit is needed to exercise ensemble inference. [Methods and limitations](METHODS.md)
