# Learning a Conditional Surrogate for Self-Interacting Dark Matter Simulations

EPFL CS-433 Machine Learning Project 2 · Yunhan Zhang, Zeming Qu, and Qianqian Li

The surrogate takes a single 100 × 100 projected cold dark matter (CDM) density map and predicts three matched, positive linear-density maps for self-interacting dark matter (SIDM) at 0.1, 0.3, and 1.0 cm²/g. Inference uses the CDM image and features derived from its pixel grid. The frozen population has 1,042 snapshot halos and 3,126 projections over four redshifts.

| Model ID | Method |
|---|---|
| `identity` | Identity repeats the CDM map in each output channel |
| `simple-function-logratio` | Simple Function fits five shared parameters for the mass-independent annular log-ratio |
| `rf` | Random Forest uses eight image-derived pixel features and a multi-output estimator |
| `matched-unet` | U-Net predicts three log-ratio channels from standardized log CDM and radius |
| `padt-radial` | PADT-Net models annular response with a radial expert and image detail with an adaptive spatial branch |

PADT-Net uses a fit-only empirical prior, 104 radial features, and hard annular normalization. The spatial branch modulates high-frequency detail, while annular normalization enforces the radial expert's mean-density prediction in each ring. [Methods and scoring](docs/METHODS.md) · [Architecture figure](results/development/shared/figure1_architecture.pdf)

## Internal held-out results

| Model | Log MAE (dex) | LF-MAE (dex) | HF-MAE (dex) | Radial Change MAE (pp) | Central Contrast MAE (pp) |
|---|---:|---:|---:|---:|---:|
| Identity | 0.09664 | 0.06950 | 0.04767 | 7.041 | 11.510 |
| Simple Function | 0.09658 | 0.06943 | 0.04767 | 6.669 | **8.570** |
| Random Forest | 0.07786 | 0.06056 | 0.03394 | 6.390 | 8.624 |
| U-Net | **0.07489** | **0.05947** | **0.03224** | 7.629 | 8.760 |
| PADT-Net | 0.07751 | 0.06011 | 0.03424 | **6.083** | 8.611 |

Lower is better. The Simple Function has the lowest Central Contrast MAE. PADT-Net reduces Radial Change MAE by 20.3% relative to U-Net, while U-Net leads on the three spatial errors. Each fitted method averages five fold members in decoded linear density for the 208 internal held-out halos. Development results instead use five-fold out-of-fold predictions, one member per projection. These protocols do not support a direct estimate of a generalization gap. [Full-precision held-out table](results/heldout/heldout/main/table1_benchmark.csv) · [Development benchmark](results/development/development/main/table1_benchmark.csv)

Historical exploratory work exposed targets in the internal held-out cohort. Halo lineage across snapshots is unknown. Bootstrap intervals condition on the fitted members and the observed snapshot halos and omit variation across independent training seeds. A single 2D projection also limits what can be inferred about 3D structure. [Provenance and protocol](docs/PROVENANCE.md)

## Reproduction

1. **Inspect evidence.** Open the full publication packages in [results](results/README.md), including both benchmarks, EDA, ablations and paired bootstrap tables. This requires no dataset or GPU.
2. **Predict with fitted models.** Use the included analytical coefficients and neural checkpoints with authorized CDM maps. RF inference requires the external fitted estimators and their fit statistics or fresh fits. [Pretrained artifacts](pretrained/README.md)
3. **Reproduce from scratch.** Prepare the frozen split, fit and evaluate all five models, run the ablations, and generate new tables and figures. Formal neural training requires CUDA BF16. [Complete commands](docs/REPRODUCIBILITY.md)

### Install and run a CPU smoke test

Use Python 3.11 or newer on a POSIX system. The fixture is synthetic and the training settings are reduced.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py inspect
python run.py verify-release
python -m scripts.make_smoke_fixture work/fixture
python run.py prepare-data --data work/fixture/fixture.pkl --split-manifest work/fixture/split.npz \
  --smoke --out work/smoke-prepared
python run.py cross-validate --cache work/smoke-prepared --device cpu --fold 0 --out work/smoke-cv
python -m unittest discover -s tests -v
```

### Prepare the real data and reproduce the benchmark

Request the original `bahamas_matched.pkl` from the hosting lab through the project authors or an authorized custodian. Place it in `data/`. Reviewer access depends on the lab's sharing permissions. [Data format, acquisition and split](docs/DATA.md)

```bash
python run.py prepare-data --data data/bahamas_matched.pkl --out work/prepared
python run.py verify-data --cache work/prepared
python run.py infer --cache work/prepared --model simple-function-logratio --fold 0 \
  --pretrained --limit 3 --out work/pretrained-simple
bash scripts/reproduce_development.sh data/bahamas_matched.pkl work
```

The script runs EDA, five-fold cross-validation, the complete architecture and loss ablations, and development publication generation. For individual runs and separate held-out inference, freezing, scoring and publication commands, follow the [reproduction guide](docs/REPRODUCIBILITY.md). Generated outputs default to or are documented under `work/`. The checked-in results remain available for inspection.

## Repository contents

| Path | Contents |
|---|---|
| [run.py](run.py), [configs/](configs/) | Primary CLI and frozen benchmark, neural and ablation settings |
| [data/frozen_split.npz](data/frozen_split.npz) | Frozen grouping, split and fold manifest |
| [cdm_sidm/](cdm_sidm/) | Data preparation, models, training, evaluation, experiments and publication code |
| [pretrained/](pretrained/README.md), [results/](results/README.md) | Fitted members, full publication packages and provenance |
| [scripts/](scripts/), [tests/](tests/), [docs/](docs/) | Reproduction, regression tests and scientific documentation |

## References and acknowledgements

We thank the hosting lab for supplying the matched projections and the EPFL CS-433 staff for project support. The simulations, model families and numerical libraries are described in [BAHAMAS](https://doi.org/10.1093/mnras/stw2792), [BAHAMAS-SIDM](https://academic.oup.com/mnras/article/488/3/3646/5530780), [Random Forests](https://doi.org/10.1023/A:1010933404324), [U-Net](https://arxiv.org/abs/1505.04597), [NumPy](https://doi.org/10.1038/s41586-020-2649-2), [SciPy](https://doi.org/10.1038/s41592-019-0686-2), [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html), [PyTorch](https://pytorch.org/), [joblib](https://joblib.readthedocs.io/), and [Matplotlib](https://doi.org/10.1109/MCSE.2007.55).
