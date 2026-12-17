# Learning CDM-to-SIDM Density Transformations: Balancing Spatial Reconstruction and Physical Fidelity

EPFL CS-433 Machine Learning — Project 2, ML4Science · Yunhan Zhang, Zeming Qu, and Qianqian Li

## Project overview

This project investigates whether projected self-interacting dark matter (SIDM) density maps can be predicted from a single cold dark matter (CDM) projection. We compare analytical, classical machine learning and neural network approaches, and introduce PADT-Net to improve the recovery of physically meaningful radial density responses. The experiments demonstrate a trade-off between spatial reconstruction accuracy and radial physical fidelity.

One 100 × 100 CDM map predicts three positive density maps at 0.1, 0.3 and 1.0 cm²/g. The frozen population comprises 1,042 snapshot halos and 3,126 projections. Development uses five grouped out-of-fold (OOF) splits on 834 halos. The 208 internal held-out halos use five-member linear-density ensembles, with Identity evaluated once.

## Methods and main findings

| Model ID | Method |
|---|---|
| `identity` | Identity repeats CDM for each target |
| `simple-function-logratio` | Simple Function fits a mass-independent annular log-ratio |
| `rf` | Random Forest uses eight map-derived features and a multi-output estimator |
| `matched-unet` | U-Net predicts three log-ratio channels from standardized log CDM and radius |
| `padt-radial` | PADT-Net combines predicted annular means with adaptive spatial detail |

**Internal held-out benchmark**

| Model | Log MAE (dex) | LF-MAE (dex) | HF-MAE (dex) | Radial Change MAE (pp) | Central Contrast MAE (pp) |
|---|---:|---:|---:|---:|---:|
| Identity | 0.09664 | 0.06950 | 0.04767 | 7.041 | 11.510 |
| Simple Function | 0.09658 | 0.06943 | 0.04767 | 6.669 | **8.570** |
| Random Forest | 0.07786 | 0.06056 | 0.03394 | 6.390 | 8.624 |
| U-Net | **0.07489** | **0.05947** | **0.03224** | 7.629 | 8.760 |
| PADT-Net | 0.07751 | 0.06011 | 0.03424 | **6.083** | 8.611 |

U-Net leads Log, LF and HF MAE. PADT-Net leads radial change MAE among the five full-map methods, reducing it by 20.3% against U-Net and 4.8% against Random Forest while increasing Log MAE by 3.5% against U-Net. Simple Function has the lowest numerical central contrast MAE. [Methods](docs/METHODS.md) · [Development CSV](results/development/development/main/table1_benchmark.csv) · [Internal held-out CSV](results/heldout/heldout/main/table1_benchmark.csv)

## Quick start · Workflow A

The CPU quick start was verified with Python 3.12.11 on macOS ARM64. Use Python 3.12 for these commands. The original formal experiments used Python 3.11.7 with CUDA 12.1 and BF16. GitHub access is required if the repository is private. The submission link must use the final reviewed commit permalink in the form `https://github.com/qianqian0754/ml-dark-matter/tree/<final-commit-sha>`. [CPU verification record](docs/PROVENANCE.md#final-submission-verification-december-17-2026) · [Formal environment](docs/REPRODUCIBILITY.md#environment) · [Approved scientific release](https://github.com/qianqian0754/ml-dark-matter/tree/650e3e2514e5a82eb424e1922aee1556cf9c0e64)

```bash
git clone --branch main https://github.com/qianqian0754/ml-dark-matter.git
cd ml-dark-matter
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python run.py inspect
python run.py verify-release
python -m scripts.make_smoke_fixture work/fixture
python run.py prepare-data --data work/fixture/fixture.pkl --split-manifest work/fixture/split.npz --smoke --out work/smoke-prepared
python run.py cross-validate --cache work/smoke-prepared --device cpu --fold 0 --out work/smoke-cv
python -m unittest discover -s tests -v
```

The run requires no original dataset, RF files, GPU or Kuma account. Expect verified release hashes, five sets of fold-0 predictions and receipts under `work/smoke-cv/predictions/`, one `overall_benchmark.csv` under `work/smoke-cv/scores/partial-*/` with finite metrics for all five models, and passing tests. Use new fixture and output directories for a new run. The synthetic CPU workflow verifies executability. It does not reproduce the scientific benchmark values reported in the paper.

To check a submitted snapshot, set `SUBMISSION_SHA` to the commit in the submission link and run `git checkout --detach "$SUBMISSION_SHA"` after cloning and before setup.

## Dataset and pretrained models

Download the original instructor-provided `bahamas_matched.pkl` from Google Drive. If prompted, sign in to Google and contact the dataset owner if you cannot access the file. Anonymous automatic downloading has not been established and is not required. The file is excluded from GitHub because of its size. No access to an author's Kuma account or local machine is required. [Original Google Drive file](https://drive.google.com/file/d/1QRngEqY3yrr5o9syF0pZfxqL9_oRHIEk/view) 

The dataset was provided by our collaborating research lab. Access to the Google Drive link may depend on the permissions granted by the data provider.

Save the file at `data/bahamas_matched.pkl` or set `DATA` to your existing file. Size is **1,150,812,215 bytes**. SHA-256 is `f86c16868f4b5e42e0c73c802b1f2961cf3bcf3d476f6d8c7fd2dde8ac0b735c`. The verifier reads the file in place. Preparation verifies the raw input, then extracts only the frozen development density rows. Success produces receipts in `work/prepared` and verifies 2,502 development projections. [Data acquisition and split](docs/DATA.md)

```bash
DATA=${DATA:-data/bahamas_matched.pkl}
python scripts/download_data.py --verify-only --data "$DATA"
python run.py prepare-data --data "$DATA" --out work/prepared
python run.py verify-data --cache work/prepared
python run.py eda --cache work/prepared --out work/eda
```

Real-data EDA writes development cohort counts, density distributions, representative maps, and radial and central responses under `work/eda/`.

The repository ships five Simple Function fits and ten neural checkpoints with preprocessing statistics and hashes. The five original RF estimators require an authorized custodian and the compatible deserialization environment. If unavailable, fit only RF with the frozen CPU configuration. These new fits have their own receipts. The command writes `work/rf-cv/fits/rf/fold{0,1,2,3,4}/` and an RF-only evaluation under `work/rf-cv/scores/`. [RF layout, original environment and integrity policy](pretrained/README.md)

```bash
python run.py cross-validate --cache work/prepared --model rf --device cpu --out work/rf-cv
```

## Reproduce published benchmark results · Workflow B

Prerequisites are the verified dataset and either the authorized original RF members or RF-only refits. Activate the pinned RF environment for the original members, or keep the environment used to fit the refits. The script verifies all members, predicts one development outer fold per member, and freezes CDM-only internal held-out ensemble forecasts. Both routes reuse shipped analytical and neural members. [Environment for the original RF members](pretrained/README.md#original-random-forest-members)

```bash
# Original RF route. Set RF_DIR to your authorized copy before running.
python scripts/reproduce_pretrained.py --data "$DATA" --cache work/prepared --rf-dir "${RF_DIR:?Set RF_DIR}" --population both --out work/benchmark

# Alternative with RF-only refits. Give this run its own output directory.
python scripts/reproduce_pretrained.py --data "$DATA" --cache work/prepared --rf-fits work/rf-cv/fits --population both --out work/benchmark-refit
```

Development success creates `development/paper/development/main/table1_benchmark.csv` and plots, with all 25 model-fold forecasts and a full-precision reference comparison. Held-out success at this stage creates `heldout/frozen/completion.json` and prints the continuation commands. Run just one cohort with `--population development` or `--population heldout`. Before scoring, the authorized reviewer must review the freeze receipt and set `SCORER` to their own identity. The commands below use the original RF run. For the refit route set `RUN=work/benchmark-refit`.

```bash
RUN=${RUN:-work/benchmark}
H="$RUN/heldout"
python run.py authorize-heldout-scoring --frozen "$H/frozen" --author "${SCORER:?Set SCORER}" --confirmation score-frozen-internal-holdout --out "$H/authorization"
python run.py score-heldout --manifest "$H/manifest" --cdm "$H/cdm" --predictions "$H/predictions" --frozen "$H/frozen" --authorization "$H/authorization" --raw "$DATA" --out "$H/scores"
python run.py publish-heldout --scores "$H/scores" --out "$H/paper"
python scripts/compare_results.py --reference results/development/development/main/table1_benchmark.csv --actual "$RUN/development/paper/development/main/table1_benchmark.csv"
python scripts/compare_results.py --reference results/heldout/heldout/main/table1_benchmark.csv --actual "$H/paper/heldout/main/table1_benchmark.csv"
```

Both comparisons display each full-precision metric and its differences. Supply `--atol` or `--rtol` only for an explicit acceptance policy. [Scoring protocol and individual commands](docs/REPRODUCIBILITY.md)

## Full experimental reproduction · Workflow D

Starting from the verified dataset, run the formal environment on a compatible CUDA 12.1 host with native BF16. RF fitting and serialization also require substantial CPU time, memory and disk. The command places the prepared cache, EDA, five-model CV, six ablation groups and the publication under `work/full-development/`. Passing it to the fitted benchmark script with `--fits work/full-development/cv/fits` produces a new held-out freeze for the same explicit scoring procedure. [GPU installation, analytical investigation and complete commands](docs/REPRODUCIBILITY.md)

```bash
bash scripts/reproduce_development.sh "$DATA" work/full-development
python scripts/reproduce_pretrained.py --data "$DATA" --cache work/full-development/prepared --fits work/full-development/cv/fits --population heldout --out work/full-benchmark
```

## Figures and tables · Workflow C

The published [architecture](results/development/shared/figure1_architecture.pdf), [held-out spatial example](results/heldout/heldout/main/figure2_spatial_reconstruction.pdf), [held-out physical responses](results/heldout/heldout/main/figure3_physical_fidelity.pdf), and [component ablations](results/development/development/main/table2_component_ablation.csv) need no compute to view. With the verified score directories from Workflow B, the following commands regenerate benchmark figures and tables under separate output directories. Recomputing ablation scores requires the corresponding forecasts. Producing missing forecasts requires the matching fitted variants or refits. [Evidence map and input requirements](results/README.md)

```bash
python run.py publish-development-benchmark --scores "$RUN/development/scores" --out work/rendered-development
python run.py publish-heldout --scores "$H/scores" --out work/rendered-heldout
```

## Repository structure

| Path | Contents |
|---|---|
| [run.py](run.py), [configs/](configs/) | Reviewer CLI and frozen experiment settings |
| [data/](data/), [cdm_sidm/](cdm_sidm/) | Frozen split, data handling, models, training, metrics and publication |
| [pretrained/](pretrained/README.md), [results/](results/README.md) | Fitted artifacts, published results and inventories |
| [scripts/](scripts/), [tests/](tests/), [docs/](docs/) | Reproduction entry points, verification tests and scientific documentation |

## Reproducibility and limitations

The [verification record](docs/PROVENANCE.md) lists executed CPU workflows and external prerequisites. The historical formal experiments used Kuma. Ordinary data preparation, CPU verification, inference and evaluation run locally. CUDA BF16 is needed to refit the formal neural models. Original dataset and RF access remain subject to the owner's or custodian's permissions. Earlier exploratory work accessed targets from the internal held-out cohort, and halo ancestry across redshifts is unknown. Refits across software and hardware environments can differ numerically.

### Intended Use and Scientific Limitations

These research prototypes predict SIDM density maps from CDM projections. Keep model-generated predictions distinguishable from direct physics-based simulation outputs by labeling them as predictions when storing, sharing, or using them in subsequent analyses.

Validate predictions against the accuracy requirements of each intended application, especially for radial density changes and central density contrasts. Use high-precision physics-based simulations wherever application-specific validation has yet to establish that the models meet those requirements.

## References and acknowledgements

We thank the hosting lab for supplying the matched projections and the EPFL CS-433 staff for project support. The simulations, model families and numerical libraries are described in [BAHAMAS](https://doi.org/10.1093/mnras/stw2792), [BAHAMAS-SIDM](https://academic.oup.com/mnras/article/488/3/3646/5530780), [Random Forests](https://doi.org/10.1023/A:1010933404324), [U-Net](https://arxiv.org/abs/1505.04597), [NumPy](https://doi.org/10.1038/s41586-020-2649-2), [SciPy](https://doi.org/10.1038/s41592-019-0686-2), [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html), [PyTorch](https://pytorch.org/), [joblib](https://joblib.readthedocs.io/), and [Matplotlib](https://doi.org/10.1109/MCSE.2007.55).
